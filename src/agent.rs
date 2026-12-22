//! Agent loop: model/tool round-trips and direct workspace shell commands.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::config::{self, Backend, Config, LlmSettings};
use crate::install;
use crate::llm::{LlmClient, is_tools_unsupported};
use crate::mistl;
use crate::process;
use crate::prompt;
use crate::tools::{self, Toolbox};
use crate::types::{
    AgentEvent, Approval, Message, MistlOp, Role, Safety, ToolCall, ToolMode, ToolOutput, ToolSpec,
    UserCommand,
};
use crate::workspace::Workspace;

mod compact;

pub struct AgentHandle {
    pub commands: mpsc::UnboundedSender<UserCommand>,
    pub events: mpsc::UnboundedReceiver<AgentEvent>,
    cancel: Arc<Mutex<CancellationToken>>,
}

impl AgentHandle {
    /// Abort the in-flight user turn (model stream and running tool).
    pub fn cancel_turn(&self) {
        self.cancel.lock().unwrap().cancel();
    }
}

struct Agent {
    cfg: Config,
    llm: LlmClient,
    toolbox: Toolbox,
    workspace_prompt: String,
    pending_shell: PendingShell,
    shell_sequence: u64,
    messages: Vec<Message>,
    /// What the user asked for in this conversation, kept next to summaries.
    user_requests: Vec<String>,
    context: compact::Context,
    mode: ToolMode,
    catalog: String,
    auto_approve: bool,
    /// The LLM endpoint is known (always true for a custom backend; for the
    /// mistl backend it needs the daemon and `ai serve`).
    endpoint_ready: bool,
    /// mistl was found when the session started, so the mistl tools are on.
    /// Workspace tools remain available without mistl.
    mistl_ready: bool,
    tx: mpsc::UnboundedSender<AgentEvent>,
    model_catalog: HashMap<String, CachedModels>,
}

struct CachedModels {
    base_url: Option<String>,
    api_key: Option<String>,
    fetched: Instant,
    models: Vec<String>,
}

const NO_MISTL_HINT: &str = "mistl was not found. Run /mistl install (or `mistan --install-mistl`) \
to download it, or point mistan at it with --mistl / mistl_bin.";

/// Why a turn ended early.
#[derive(Debug)]
enum TurnError {
    RoundLimit(usize),
    RepeatedTools,
    /// Cancelled, or the model could not answer.
    Failed(anyhow::Error),
}

/// Latest requests remembered for summaries.
const MAX_REMEMBERED_REQUESTS: usize = 32;

#[derive(Default)]
struct PendingShell(Vec<String>);

impl PendingShell {
    fn push(&mut self, command: &str, output: &ToolOutput) {
        self.0.push(format!(
            "[The user ran a shell command in the workspace]\n$ {command}\n{}",
            output.text
        ));
    }

    fn prepend(&mut self, text: String) -> String {
        if self.0.is_empty() {
            return text;
        }
        let mut notes = std::mem::take(&mut self.0).join("\n\n");
        notes.push_str("\n\n");
        notes.push_str(&text);
        notes
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

/// Rewrite native tool history without retaining any tool-only wire fields.
fn prompt_history(messages: &[Message]) -> Vec<Message> {
    let mut history = Vec::new();
    let mut titles = HashMap::new();
    let mut results = Vec::new();
    for message in messages {
        if message.role == Role::Tool {
            let title = message
                .tool_call_id
                .as_ref()
                .and_then(|id| titles.get(id))
                .cloned()
                .unwrap_or_else(|| "tool (unknown call)".into());
            let text = message.content.clone().unwrap_or_default();
            // Native history stores only text. Commands carry an exit code;
            // file and process tools report failures with an error prefix.
            let first = text.lines().next().unwrap_or_default();
            let ok = if first.starts_with("exit code:") {
                first == "exit code: 0" && !text.contains("[note]")
            } else {
                !first.starts_with("error:")
                    && !first.starts_with("refused:")
                    && first != "cancelled"
                    && first != "the user declined to run this command"
            };
            results.push((title, ToolOutput { text, ok }));
            continue;
        }
        if !results.is_empty() {
            history.push(Message::user(prompt::format_prompt_results(&results)));
            results.clear();
        }
        let mut content = message.content.clone().unwrap_or_default();
        if message.role == Role::Assistant {
            for call in &message.tool_calls {
                let (title, fence, command) =
                    match tools::parse_call(&call.function.name, &call.function.arguments) {
                        Ok(inv) => {
                            let title = tools::title(&inv);
                            let (fence, command) = tools::prompt_render(&inv);
                            (title, fence, command)
                        }
                        Err(e) => (
                            call.function.name.clone(),
                            match call.function.name.as_str() {
                                mistl::TOOL_MISTL => "mistl",
                                mistl::TOOL_HELP => "mistl-help",
                                _ => "tool",
                            },
                            format!(
                                "# invalid tool call: {e}\n# {} {}",
                                call.function.name, call.function.arguments
                            ),
                        ),
                    };
                titles.insert(call.id.clone(), title);
                if !content.is_empty() {
                    content.push_str("\n\n");
                }
                content.push_str(&format!("```{fence}\n{command}\n```"));
            }
        }
        history.push(Message {
            role: message.role,
            content: Some(content),
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }
    if !results.is_empty() {
        history.push(Message::user(prompt::format_prompt_results(&results)));
    }
    history
}

/// Spawn the agent task on the current tokio runtime.
pub fn spawn(cfg: Config, workspace: Workspace) -> Result<AgentHandle> {
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UserCommand>();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let cancel = Arc::new(Mutex::new(CancellationToken::new()));

    let instructions = workspace.instructions();
    if !instructions.is_empty() {
        let names: Vec<_> = instructions.into_iter().map(|(name, _)| name).collect();
        let _ = ev_tx.send(AgentEvent::Info(format!(
            "project instructions: {}",
            names.join(", ")
        )));
    }

    let mut agent = Agent {
        llm: LlmClient::new(&cfg)?,
        workspace_prompt: workspace.prompt_section(),
        toolbox: Toolbox::new(&cfg, workspace),
        pending_shell: PendingShell::default(),
        shell_sequence: 1,
        messages: Vec::new(),
        user_requests: Vec::new(),
        context: compact::Context::new(cfg.context_window),
        mode: cfg.tool_mode,
        catalog: String::new(),
        auto_approve: cfg.auto_approve,
        endpoint_ready: false,
        mistl_ready: false,
        tx: ev_tx,
        model_catalog: HashMap::new(),
        cfg,
    };
    let cancel_slot = cancel.clone();
    tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            // Every command gets a fresh token so Esc can interrupt slow ones.
            let token = CancellationToken::new();
            *cancel_slot.lock().unwrap() = token.clone();
            match cmd {
                UserCommand::Send(text) => {
                    agent.turn(text, &token).await;
                    let _ = agent.tx.send(AgentEvent::TurnDone);
                }
                UserCommand::Clear => agent.clear(),
                UserCommand::Compact(focus) => {
                    agent.compact_now(&focus, &token).await;
                    agent.send(AgentEvent::TurnDone);
                }
                UserCommand::SetModel(m) => {
                    agent.cfg.set_model(m.clone());
                    agent.llm.set_model(m.clone());
                    agent.context.reset();
                    agent.send(AgentEvent::Info(format!("model: {m}")));
                }
                UserCommand::SetEffort(e) => {
                    let e = config::normalize_effort(e);
                    agent.cfg.reasoning_effort = e.clone();
                    agent.llm.set_reasoning_effort(e.clone());
                    agent.send(AgentEvent::Info(format!(
                        "reasoning effort: {}",
                        e.as_deref().unwrap_or("default")
                    )));
                }
                UserCommand::Configure(s) => agent.configure(*s),
                UserCommand::ListModels(probe) => {
                    agent.list_models(probe.map(|s| *s), &token).await
                }
                UserCommand::Mistl(op) => {
                    agent.mistl_op(op, &token).await;
                    agent.send(AgentEvent::TurnDone);
                }
                UserCommand::Shell(command) => {
                    agent.shell(command, &token).await;
                    agent.send(AgentEvent::TurnDone);
                }
            }
        }
        agent.toolbox.processes.stop_all();
    });

    Ok(AgentHandle {
        commands: cmd_tx,
        events: ev_rx,
        cancel,
    })
}

impl Agent {
    fn send(&self, ev: AgentEvent) {
        let _ = self.tx.send(ev);
    }

    fn report(&self, e: anyhow::Error) {
        if e.to_string() == "cancelled" {
            self.send(AgentEvent::Info("cancelled".into()));
        } else {
            self.send(AgentEvent::Error(format!("{e:#}")));
        }
    }

    fn system_prompt(&self) -> String {
        prompt::system_prompt(
            self.mode,
            self.mistl_ready,
            &self.catalog,
            &self.workspace_prompt,
        )
    }

    fn clear(&mut self) {
        self.messages.truncate(1);
        self.user_requests.clear();
        self.pending_shell.clear();
    }

    async fn shell(&mut self, command: String, token: &CancellationToken) {
        if command.trim().is_empty() {
            self.send(AgentEvent::Info("enter a command after !".into()));
            return;
        }
        // A fresh id keeps multiple direct commands distinct in the UI.
        let id = format!("shell-{}", self.shell_sequence);
        self.shell_sequence += 1;
        self.send(AgentEvent::ToolStart {
            id: id.clone(),
            title: format!("! {command}"),
        });
        let tx = self.tx.clone();
        let live_id = id.clone();
        let mut on_output = move |chunk: &str| {
            let _ = tx.send(AgentEvent::ToolOutput {
                id: live_id.clone(),
                chunk: chunk.into(),
            });
        };
        let spec = process::shell_command(&command, &self.toolbox.workspace.root);
        let output = process::run(&spec, None, token, &mut on_output).await;
        self.pending_shell.push(&command, &output);
        self.send(AgentEvent::ToolEnd {
            id,
            ok: output.ok,
            output: output.text,
        });
    }

    /// Run `fut`, turning cancellation into the `"cancelled"` error.
    async fn cancellable<T>(
        token: &CancellationToken,
        fut: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        tokio::select! {
            _ = token.cancelled() => Err(anyhow::anyhow!("cancelled")),
            r = fut => r,
        }
    }

    /// Start the mistl daemon if it is down (best effort; reports a notice).
    async fn start_daemon(&self, token: &CancellationToken) {
        if !self.toolbox.mistl.is_available() {
            return;
        }
        match Self::cancellable(token, self.toolbox.mistl.ensure_daemon(token)).await {
            Ok(true) => self.send(AgentEvent::Info("started the mistl daemon".into())),
            Ok(false) => {}
            Err(e) if e.to_string() == "cancelled" => {}
            Err(e) => self.send(AgentEvent::Info(format!("{e:#}"))),
        }
    }

    /// Find the mistl local API: needs mistl, a running daemon, and `ai serve`.
    async fn discover_mistl_api(&self, token: &CancellationToken) -> Result<String> {
        if !self.toolbox.mistl.is_available() {
            anyhow::bail!(
                "the mistl AI network needs mistl, which was not found. Run /mistl install, or \
                 open /settings and use an OpenAI-compatible API instead."
            );
        }
        self.start_daemon(token).await;
        let listen = Self::cancellable(token, self.toolbox.mistl.serve_start(token)).await?;
        Ok(format!("http://{listen}/v1"))
    }

    async fn ensure_endpoint(&mut self, token: &CancellationToken) -> Result<()> {
        if self.endpoint_ready {
            return Ok(());
        }
        if self.cfg.backend == Backend::Mistl {
            let url = self.discover_mistl_api(token).await?;
            self.send(AgentEvent::Info(format!("AI network: via mistl ({url})")));
            self.llm.set_base_url(url);
        }
        self.endpoint_ready = true;
        Ok(())
    }

    /// Apply new LLM settings, save them, and start a fresh conversation.
    fn configure(&mut self, s: LlmSettings) {
        let mut cfg = self.cfg.clone();
        if let Err(e) = s.apply(&mut cfg) {
            self.send(AgentEvent::Error(format!("{e:#}")));
            return;
        }
        let llm = match LlmClient::new(&cfg) {
            Ok(l) => l,
            Err(e) => {
                self.send(AgentEvent::Error(format!("{e:#}")));
                return;
            }
        };
        let saved = match cfg.config_path.as_deref() {
            Some(path) => match config::save_settings(path, &s) {
                Ok(()) => format!("saved to {}", path.display()),
                Err(e) => format!("not saved: {e:#}"),
            },
            None => "not saved: no config path".into(),
        };
        self.mode = cfg.tool_mode;
        self.llm = llm;
        self.cfg = cfg;
        self.messages.clear();
        self.user_requests.clear();
        self.context.reset();
        self.pending_shell.clear();
        self.endpoint_ready = false;
        self.mistl_ready = false;
        self.model_catalog.clear();
        self.send(AgentEvent::SettingsApplied(LlmSettings::from_config(
            &self.cfg,
        )));
        self.send(AgentEvent::Info(format!(
            "settings applied; new conversation ({saved})"
        )));
    }

    async fn list_models(&mut self, probe: Option<LlmSettings>, token: &CancellationToken) {
        let result = async {
            let settings = probe.unwrap_or_else(|| LlmSettings::from_config(&self.cfg));
            let mut cfg = self.cfg.clone();
            settings.apply(&mut cfg)?;
            if cfg.backend == Backend::Custom
                && !settings.selected_provider().is_some_and(|p| p.enabled)
                && settings.default_ref.is_some()
            {
                anyhow::bail!("{}", config::text::get("unavailable"));
            }
            let id = if cfg.backend == Backend::Mistl {
                "mistl".into()
            } else {
                format!(
                    "http:{}",
                    cfg.default_ref
                        .as_ref()
                        .map(|r| r.provider_id.as_str())
                        .unwrap_or("")
                )
            };
            if let Some(cached) = self.model_catalog.get(&id).filter(|c| {
                c.base_url == cfg.base_url
                    && c.api_key == cfg.api_key
                    && c.fetched.elapsed() < Duration::from_secs(10)
            }) {
                return Ok(cached.models.clone());
            }
            let mut client = LlmClient::new(&cfg)?;
            if cfg.backend == Backend::Mistl {
                client.set_base_url(self.discover_mistl_api(token).await?);
            }
            let models = client.list_models(token).await?;
            self.model_catalog.insert(
                id,
                CachedModels {
                    base_url: cfg.base_url,
                    api_key: cfg.api_key,
                    fetched: Instant::now(),
                    models: models.clone(),
                },
            );
            Ok(models)
        }
        .await;
        match result {
            Ok(models) => self.send(AgentEvent::Models {
                models,
                error: None,
            }),
            Err(e) => self.send(AgentEvent::Models {
                models: Vec::new(),
                error: Some(format!("{e:#}")),
            }),
        }
    }

    async fn mistl_op(&mut self, op: MistlOp, token: &CancellationToken) {
        match op {
            MistlOp::Info => {
                let found = self.toolbox.mistl.is_available();
                self.send(AgentEvent::MistlAvailable(found));
                self.send(AgentEvent::Info(if found {
                    format!("mistl: {}", self.toolbox.mistl.bin())
                } else {
                    NO_MISTL_HINT.to_string()
                }));
            }
            MistlOp::Start => {
                if !self.toolbox.mistl.is_available() {
                    self.send(AgentEvent::Error(NO_MISTL_HINT.into()));
                    return;
                }
                match Self::cancellable(token, self.toolbox.mistl.ensure_daemon(token)).await {
                    Ok(true) => self.send(AgentEvent::Info("started the mistl daemon".into())),
                    Ok(false) => self.send(AgentEvent::Info(
                        "the mistl daemon is already running".into(),
                    )),
                    Err(e) => self.report(e),
                }
            }
            MistlOp::Install => {
                if let Err(e) = self.install_mistl(token).await {
                    self.report(e);
                }
            }
        }
    }

    async fn install_mistl(&mut self, token: &CancellationToken) -> Result<()> {
        let dest = install::install_path()
            .ok_or_else(|| anyhow::anyhow!("cannot determine the install location"))?;
        self.send(AgentEvent::Info(
            "looking up the latest mistl release…".into(),
        ));
        let release = Self::cancellable(token, install::latest_release()).await?;

        let (reply, rx) = oneshot::channel();
        self.send(AgentEvent::ApprovalRequest {
            title: format!(
                "Download mistl {} from github.com/tik-choco/mistl and install it to {}?",
                release.tag,
                dest.display()
            ),
            reason: "Downloads an executable and verifies it against the release's \
                     SHA256SUMS.txt (the checksum list itself is not signature-checked)."
                .into(),
            reply,
        });
        let answer = tokio::select! {
            _ = token.cancelled() => Approval::No,
            a = rx => a.unwrap_or(Approval::No),
        };
        if answer == Approval::No {
            self.send(AgentEvent::Info("install declined".into()));
            return Ok(());
        }
        if answer == Approval::Always {
            // The UI already shows auto-approve; keep both sides in agreement.
            self.auto_approve = true;
        }

        self.send(AgentEvent::Info(format!(
            "downloading {}…",
            release.asset_name
        )));
        let path = Self::cancellable(token, install::install_release(&release, &dest)).await?;
        let path = path.to_string_lossy().into_owned();
        self.cfg.mistl_bin = path.clone();
        self.toolbox.mistl.set_bin(path.clone());
        if !self.mistl_ready {
            // Rebuild the system prompt and catalog on the next message.
            self.messages.clear();
            self.user_requests.clear();
            self.endpoint_ready = false;
        }
        self.send(AgentEvent::MistlAvailable(true));
        self.send(AgentEvent::Info(format!(
            "installed mistl {} at {path}. The daemon starts automatically with your next message.",
            release.tag
        )));
        Ok(())
    }

    fn fallback_to_prompt(&mut self, err: &anyhow::Error) -> bool {
        if self.mode != ToolMode::Native || !is_tools_unsupported(err) {
            return false;
        }
        self.mode = ToolMode::Prompt;
        self.messages = prompt_history(&self.messages);
        self.messages[0] = Message::system(self.system_prompt());
        self.send(AgentEvent::Info(
            "the AI provider does not support tools; switched to prompt mode".into(),
        ));
        self.send(AgentEvent::ToolModeChanged(self.mode));
        true
    }

    fn specs(&self) -> Vec<ToolSpec> {
        if self.mode == ToolMode::Native {
            tools::specs(self.mistl_ready, &self.toolbox.workspace)
        } else {
            Vec::new()
        }
    }

    async fn turn(&mut self, text: String, token: &CancellationToken) {
        match self.run_turn(text, token).await {
            Ok(_) => {}
            Err(TurnError::RoundLimit(limit)) => self.send(AgentEvent::Info(format!(
                "step limit reached ({limit} model calls); send another message to continue"
            ))),
            Err(TurnError::RepeatedTools) => self.send(AgentEvent::Info(
                "stopped: the agent kept repeating calls that returned the same results; send another message to continue".into(),
            )),
            Err(TurnError::Failed(_)) if token.is_cancelled() => {
                self.send(AgentEvent::Info("cancelled".into()))
            }
            Err(TurnError::Failed(e)) => self.report(e),
        }
    }

    /// Work on one user message until the model answers without calling tools.
    async fn run_turn(
        &mut self,
        text: String,
        token: &CancellationToken,
    ) -> std::result::Result<String, TurnError> {
        let cancelled = || TurnError::Failed(anyhow::anyhow!("cancelled"));
        if self.messages.is_empty() {
            self.ensure_endpoint(token)
                .await
                .map_err(TurnError::Failed)?;
            self.mistl_ready = self.toolbox.mistl.is_available();
            if self.mistl_ready {
                if self.cfg.backend == Backend::Custom {
                    self.start_daemon(token).await;
                }
                let catalog = tokio::select! {
                    _ = token.cancelled() => return Err(cancelled()),
                    c = self.toolbox.mistl.catalog() => c,
                };
                self.catalog = catalog;
            } else {
                self.send(AgentEvent::Info(format!(
                    "{NO_MISTL_HINT} Using workspace tools only."
                )));
            }
            let sys = self.system_prompt();
            self.messages.push(Message::system(sys));
        }
        self.user_requests.push(text.clone());
        if self.user_requests.len() > MAX_REMEMBERED_REQUESTS {
            self.user_requests.remove(0);
        }
        let text = self.pending_shell.prepend(text);
        self.messages.push(Message::user(text));

        let mut repeats = RepeatGuard::default();
        let mut steps = 0usize;
        loop {
            if let Some(limit) = self.cfg.max_steps.filter(|limit| steps >= *limit) {
                return Err(TurnError::RoundLimit(limit));
            }
            steps += 1;
            let mut retry = compact::Retry::default();
            let turn = loop {
                let specs = self.specs();
                self.compact_if_needed(&specs, token)
                    .await
                    .map_err(TurnError::Failed)?;
                self.send_context(&specs);
                let tx = self.tx.clone();
                let mut streamed = false;
                let res = self
                    .llm
                    .complete(
                        &self.messages,
                        &specs,
                        &mut |d| {
                            streamed = true;
                            let _ = tx.send(AgentEvent::TextDelta(d.to_string()));
                        },
                        token,
                    )
                    .await;
                self.context.streamed = streamed;
                match res {
                    Ok(t) => break t,
                    Err(e) if !token.is_cancelled() && self.fallback_to_prompt(&e) => continue,
                    Err(e) => match self.recover(&e, &specs, &mut retry, token).await {
                        Ok(true) => continue,
                        Ok(false) => return Err(TurnError::Failed(e)),
                        Err(e) => return Err(TurnError::Failed(e)),
                    },
                };
            };
            self.send(AgentEvent::AssistantDone);

            let native = self.mode == ToolMode::Native;
            let calls: Vec<ToolCall> = if native {
                self.messages.push(Message {
                    role: Role::Assistant,
                    content: (!turn.content.is_empty()).then(|| turn.content.clone()),
                    tool_calls: turn.tool_calls.clone(),
                    tool_call_id: None,
                });
                turn.tool_calls
            } else {
                self.messages.push(Message::assistant(turn.content.clone()));
                prompt::parse_prompt_calls(&turn.content)
            };
            if calls.is_empty() {
                return Ok(turn.content);
            }

            // (call id, title, output); stops early if the turn is cancelled.
            let mut results: Vec<(String, String, ToolOutput)> = Vec::new();
            let mut stuck = false;
            for call in &calls {
                let (title, mut out) = self.run_call(call, token).await;
                match repeats.check(call, &out.text) {
                    Repeat::New => {}
                    Repeat::Warn(n) => out.text.push_str(&format!(
                        "\n[agent: the same calls returned the same results {n} times in a row. Do not repeat them in this turn: to wait for a background process use process_output with wait_secs; otherwise try something else or report the current state to the user.]"
                    )),
                    Repeat::Stop => stuck = true,
                }
                results.push((call.id.clone(), title, out));
                if token.is_cancelled() {
                    break;
                }
            }

            if native {
                // Every tool_call id needs a response, even if cancelled.
                for call in &calls {
                    let text = results
                        .iter()
                        .find(|(id, _, _)| *id == call.id)
                        .map(|(_, _, o)| o.text.clone())
                        .unwrap_or_else(|| "cancelled".into());
                    self.messages
                        .push(Message::tool_result(call.id.clone(), text));
                }
            } else {
                let pairs: Vec<(String, ToolOutput)> = results
                    .iter()
                    .map(|(_, t, o)| (t.clone(), o.clone()))
                    .collect();
                self.messages
                    .push(Message::user(prompt::format_prompt_results(&pairs)));
            }

            if token.is_cancelled() {
                return Err(cancelled());
            }
            if stuck {
                return Err(TurnError::RepeatedTools);
            }
        }
    }

    async fn run_call(
        &mut self,
        call: &ToolCall,
        token: &CancellationToken,
    ) -> (String, ToolOutput) {
        let fail = |text: String| ToolOutput { text, ok: false };
        let inv = match tools::parse_call(&call.function.name, &call.function.arguments) {
            Ok(i) => i,
            Err(e) => {
                return (call.function.name.clone(), fail(format!("error: {e:#}")));
            }
        };
        let title = tools::title(&inv);
        if matches!(inv, tools::Invocation::Mistl(_)) && !self.mistl_ready {
            return (
                title,
                fail("error: mistl is unavailable; use workspace tools or /mistl install".into()),
            );
        }
        match tools::classify(&inv, &self.toolbox.workspace) {
            Safety::ReadOnly => {}
            Safety::Blocked(r) => return (title, fail(format!("refused: {r}"))),
            Safety::Mutating => {
                if !self.auto_approve {
                    let (reply, rx) = oneshot::channel();
                    self.send(AgentEvent::ApprovalRequest {
                        title: title.clone(),
                        reason: tools::approval_reason(&inv, &self.toolbox.workspace),
                        reply,
                    });
                    let answer = tokio::select! {
                        _ = token.cancelled() => Approval::No,
                        a = rx => a.unwrap_or(Approval::No),
                    };
                    match answer {
                        Approval::Yes => {}
                        Approval::Always => self.auto_approve = true,
                        Approval::No => {
                            let text = if token.is_cancelled() {
                                "cancelled"
                            } else {
                                "the user declined to run this command"
                            };
                            return (title, fail(text.into()));
                        }
                    }
                }
            }
        }
        self.send(AgentEvent::ToolStart {
            id: call.id.clone(),
            title: title.clone(),
        });
        let tx = self.tx.clone();
        let id = call.id.clone();
        let mut on_output = move |chunk: &str| {
            let _ = tx.send(AgentEvent::ToolOutput {
                id: id.clone(),
                chunk: chunk.into(),
            });
        };
        let out = self.toolbox.run(&inv, token, &mut on_output).await;
        self.send(AgentEvent::ToolEnd {
            id: call.id.clone(),
            ok: out.ok,
            output: out.text.clone(),
        });
        (title, out)
    }
}

/// Repeated tool results within one turn: the same call with the same output,
/// or a short cycle of them, e.g. a model polling a job status in a tight
/// loop. With no step limit, this is what ends a turn that is going nowhere.
#[derive(Default)]
struct RepeatGuard {
    /// Hashes of the latest calls and their results, newest last.
    recent: VecDeque<u64>,
}

#[derive(Debug, PartialEq, Eq)]
enum Repeat {
    New,
    /// The n-th identical round in a row: tell the model to stop.
    Warn(usize),
    /// Still repeating after the warning: end the turn.
    Stop,
}

impl RepeatGuard {
    const WARN_AT: usize = 3;
    const STOP_AT: usize = 6;

    /// Longest cycle of different calls that is recognized.
    const MAX_CYCLE: usize = 4;

    fn check(&mut self, call: &ToolCall, output: &str) -> Repeat {
        let mut hasher = DefaultHasher::new();
        (&call.function.name, &call.function.arguments, output).hash(&mut hasher);
        self.recent.push_back(hasher.finish());
        if self.recent.len() > Self::MAX_CYCLE * Self::STOP_AT {
            self.recent.pop_front();
        }
        let count = (1..=Self::MAX_CYCLE)
            .map(|cycle| {
                let newest = self.recent.iter().rev();
                let earlier = self.recent.iter().rev().skip(cycle);
                1 + newest.zip(earlier).take_while(|(a, b)| a == b).count() / cycle
            })
            .max()
            .unwrap_or(1);
        match count {
            n if n >= Self::STOP_AT => Repeat::Stop,
            n if n >= Self::WARN_AT => Repeat::Warn(n),
            _ => Repeat::New,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FunctionCall;

    fn workspace() -> Workspace {
        Workspace {
            root: ".".into(),
            justfile: None,
            just_bin: "just".into(),
        }
    }

    fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: arguments.into(),
            },
        }
    }

    pub(super) fn test_agent() -> (Agent, mpsc::UnboundedReceiver<AgentEvent>) {
        let cfg = Config {
            backend: Backend::Custom,
            ..Config::default()
        };
        let (tx, events) = mpsc::unbounded_channel();
        let agent = Agent {
            llm: LlmClient::new(&cfg).unwrap(),
            workspace_prompt: String::new(),
            toolbox: Toolbox::new(&cfg, workspace()),
            pending_shell: PendingShell::default(),
            shell_sequence: 1,
            user_requests: Vec::new(),
            context: compact::Context::new(cfg.context_window),
            model_catalog: HashMap::new(),
            mode: cfg.tool_mode,
            catalog: String::new(),
            messages: Vec::new(),
            auto_approve: false,
            endpoint_ready: true,
            mistl_ready: false,
            tx,
            cfg,
        };
        (agent, events)
    }

    #[test]
    fn repeat_guard_warns_stops_and_recognizes_cycles_but_not_progress() {
        let check = |guard: &mut RepeatGuard, name: &str, output: &str| {
            guard.check(&call("id", name, "{}"), output)
        };
        let mut guard = RepeatGuard::default();
        for expected in [
            Repeat::New,
            Repeat::New,
            Repeat::Warn(3),
            Repeat::Warn(4),
            Repeat::Warn(5),
            Repeat::Stop,
        ] {
            assert_eq!(check(&mut guard, "status", "same"), expected);
        }
        assert_eq!(check(&mut guard, "status", "changed"), Repeat::New);

        let mut guard = RepeatGuard::default();
        let last = (0..12)
            .map(|i| check(&mut guard, ["build", "status"][i % 2], "same"))
            .last();
        assert_eq!(last, Some(Repeat::Stop));

        // Different edits between identical test runs are not a loop.
        let mut guard = RepeatGuard::default();
        for i in 0..100 {
            let edit = call("id", "edit_file", &i.to_string());
            assert_eq!(guard.check(&edit, "edited"), Repeat::New);
            assert_eq!(check(&mut guard, "test", "failed"), Repeat::New);
        }
    }

    #[test]
    fn converts_native_history_to_prompt() {
        let calls = vec![
            call(
                "run",
                "mistl",
                r#"{"args":["mistl","ai","chat","hello \"world\"","C:\\tmp\\folder name"]}"#,
            ),
            call(
                "help",
                "mistl_help",
                r#"{"command":"mistl store folder-share --help"}"#,
            ),
            call("root", "mistl_help", "{}"),
        ];
        let input = vec![
            Message::system("system"),
            Message::user("question"),
            Message {
                role: Role::Assistant,
                content: Some("Checking.".into()),
                tool_calls: calls.clone(),
                tool_call_id: None,
            },
            Message::tool_result("run", "exit code: 0\n--- stdout ---\nhello"),
            Message::tool_result("help", "error: refused"),
            Message::tool_result("root", "cancelled"),
            Message::assistant("answer"),
            Message::user("next"),
        ];
        let converted = prompt_history(&input);
        assert_eq!(converted.len(), 6);
        assert_eq!(&converted[..2], &input[..2]);
        let content = converted[2].content.as_deref().unwrap();
        assert!(content.starts_with("Checking.\n\n```mistl\n"));
        assert!(content.contains("```mistl-help\nstore folder-share\n```"));
        assert!(content.ends_with("```mistl-help\n\n```"));
        // The parser ignores empty help blocks; the serialized history still keeps them.
        let reconstructed = prompt::parse_prompt_calls(content);
        for (original, rebuilt) in calls.iter().zip(&reconstructed) {
            assert_eq!(
                mistl::parse_call(&original.function.name, &original.function.arguments).unwrap(),
                mistl::parse_call(&rebuilt.function.name, &rebuilt.function.arguments).unwrap(),
            );
        }
        assert_eq!(reconstructed.len(), 2);
        let pairs = vec![
            (
                mistl::title(&mistl::parse_call("mistl", &calls[0].function.arguments).unwrap()),
                ToolOutput {
                    text: input[3].content.clone().unwrap(),
                    ok: true,
                },
            ),
            (
                "mistl store folder-share --help".into(),
                ToolOutput {
                    text: "error: refused".into(),
                    ok: false,
                },
            ),
            (
                "mistl --help".into(),
                ToolOutput {
                    text: "cancelled".into(),
                    ok: false,
                },
            ),
        ];
        assert_eq!(
            converted[3],
            Message::user(prompt::format_prompt_results(&pairs))
        );
        assert_eq!(&converted[4..], &input[6..]);
        for message in &converted {
            assert_ne!(message.role, Role::Tool);
            assert!(message.content.is_some());
            assert!(message.tool_calls.is_empty());
            assert!(message.tool_call_id.is_none());
        }
        assert_eq!(prompt_history(&converted), converted);
        assert_eq!(input[2].tool_calls, calls);
        let wire = serde_json::to_value(&converted).unwrap();
        for message in wire.as_array().unwrap() {
            assert!(message["content"].is_string());
            assert!(message.get("tool_calls").is_none());
            assert!(message.get("tool_call_id").is_none());
        }
    }

    #[test]
    fn conversion_handles_missing_content_and_invalid_calls() {
        let input = vec![
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: vec![call("bad", "mistl", "{bad")],
                tool_call_id: Some("stray".into()),
            },
            Message::tool_result("bad", "error: invalid arguments"),
            Message {
                role: Role::User,
                content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: Role::Tool,
                content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ];
        let converted = prompt_history(&input);
        assert!(
            converted[0]
                .content
                .as_ref()
                .unwrap()
                .contains("```mistl\n# invalid tool call:")
        );
        assert!(
            converted[1]
                .content
                .as_ref()
                .unwrap()
                .contains("$ mistl\nerror: invalid arguments")
        );
        assert_eq!(converted[2], Message::user(""));
        assert!(
            converted[3]
                .content
                .as_ref()
                .unwrap()
                .contains("$ tool (unknown call)")
        );
        assert!(prompt_history(&[]).is_empty());
        for message in converted {
            assert_ne!(message.role, Role::Tool);
            assert!(message.content.is_some());
            assert!(message.tool_calls.is_empty());
            assert!(message.tool_call_id.is_none());
        }
    }

    #[test]
    fn fallback_changes_mode_once_and_rebuilds_system_prompt() {
        let cfg = Config::default();
        let (tx, mut events) = mpsc::unbounded_channel();
        let mut agent = Agent {
            llm: LlmClient::new(&cfg).unwrap(),
            workspace_prompt: "WORKSPACE".into(),
            toolbox: Toolbox::new(&cfg, workspace()),
            pending_shell: PendingShell::default(),
            shell_sequence: 1,
            user_requests: Vec::new(),
            context: compact::Context::new(config::DEFAULT_CONTEXT_WINDOW),
            model_catalog: HashMap::new(),
            mode: cfg.tool_mode,
            catalog: "CATALOG".into(),
            messages: vec![Message::system("native"), Message::user("question")],
            auto_approve: false,
            endpoint_ready: true,
            mistl_ready: true,
            tx,
            cfg,
        };
        assert!(!agent.fallback_to_prompt(&anyhow::anyhow!("tools_unsupported")));
        let err = anyhow::Error::new(crate::llm::HttpError {
            status: 400,
            body: r#"{"error":{"code":"tools_unsupported"}}"#.into(),
        });
        assert!(agent.fallback_to_prompt(&err));
        assert_eq!(agent.mode, ToolMode::Prompt);
        assert_eq!(
            agent.messages[0],
            Message::system(prompt::system_prompt(
                ToolMode::Prompt,
                true,
                "CATALOG",
                "WORKSPACE"
            ))
        );
        assert_eq!(agent.messages[1], Message::user("question"));
        assert!(matches!(events.try_recv().unwrap(), AgentEvent::Info(s)
            if s == "the AI provider does not support tools; switched to prompt mode"));
        assert!(matches!(
            events.try_recv().unwrap(),
            AgentEvent::ToolModeChanged(ToolMode::Prompt)
        ));
        agent.messages.truncate(1);
        assert!(!agent.fallback_to_prompt(&err));
        assert_eq!(agent.mode, ToolMode::Prompt);
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn converts_workspace_history_and_keeps_options() {
        let calls = vec![
            call("just", "just", r#"{"recipe":"build","args":["--release"]}"#),
            call("bg", "just", r#"{"recipe":"serve","background":true}"#),
            call("ls", "list_dir", r#"{"path":"target"}"#),
            call(
                "find",
                "find_files",
                r#"{"glob":"**/*.exe","include_ignored":true}"#,
            ),
            call(
                "grep",
                "grep",
                r#"{"pattern":"foo","case_insensitive":true}"#,
            ),
            call(
                "read",
                "read_file",
                r#"{"path":"src/main.rs","offset":20,"limit":10}"#,
            ),
            call("sh", "shell", r#"{"command":"echo hi","background":true}"#),
            call("ps", "process_list", "{}"),
            call("out", "process_output", r#"{"id":2,"tail_bytes":100}"#),
            call("stop", "process_stop", r#"{"id":2}"#),
        ];
        let mut input = vec![Message {
            role: Role::Assistant,
            content: None,
            tool_calls: calls.clone(),
            tool_call_id: None,
        }];
        input.push(Message::tool_result("just", "exit code: 0"));
        input.push(Message::tool_result("bg", "started process 1: just serve"));
        input.push(Message::tool_result("ls", "error: directory missing"));
        let converted = prompt_history(&input);
        let rebuilt = prompt::parse_prompt_calls(converted[0].content.as_deref().unwrap());
        assert_eq!(rebuilt.len(), calls.len());
        for (original, rebuilt) in calls.iter().zip(rebuilt) {
            assert_eq!(
                tools::parse_call(&original.function.name, &original.function.arguments).unwrap(),
                tools::parse_call(&rebuilt.function.name, &rebuilt.function.arguments).unwrap()
            );
        }
        let results = converted[1].content.as_deref().unwrap();
        assert!(results.starts_with("[tool results]\n$ just build --release"));
        assert!(results.contains("$ just serve &\nstarted process 1: just serve\nstatus: ok"));
        assert!(results.contains("$ list_dir target\nerror: directory missing\nstatus: failed"));
        assert_eq!(prompt_history(&converted), converted);
    }

    #[test]
    fn pending_shell_context_is_ordered_and_consumed_once() {
        let mut pending = PendingShell::default();
        assert_eq!(pending.prepend("question".into()), "question");
        pending.push(
            "echo one",
            &ToolOutput {
                ok: true,
                text: "exit code: 0\n--- stdout ---\none".into(),
            },
        );
        pending.push(
            "bad-command",
            &ToolOutput {
                ok: false,
                text: "exit code: 1".into(),
            },
        );
        assert_eq!(
            pending.prepend("explain".into()),
            "[The user ran a shell command in the workspace]\n$ echo one\nexit code: 0\n--- stdout ---\none\n\n[The user ran a shell command in the workspace]\n$ bad-command\nexit code: 1\n\nexplain"
        );
        assert_eq!(pending.prepend("next".into()), "next");
        pending.push(
            "echo hi",
            &ToolOutput {
                ok: true,
                text: "hi".into(),
            },
        );
        pending.clear();
        assert_eq!(pending.prepend("clean".into()), "clean");
    }

    #[test]
    fn clear_and_configure_drop_pending_shell_context() {
        let cfg = Config {
            config_path: None,
            ..Config::default()
        };
        let (tx, _events) = mpsc::unbounded_channel();
        let mut agent = Agent {
            llm: LlmClient::new(&cfg).unwrap(),
            toolbox: Toolbox::new(&cfg, workspace()),
            workspace_prompt: "WORKSPACE".into(),
            pending_shell: PendingShell::default(),
            shell_sequence: 1,
            user_requests: Vec::new(),
            context: compact::Context::new(config::DEFAULT_CONTEXT_WINDOW),
            model_catalog: HashMap::new(),
            messages: vec![Message::system("system"), Message::user("old")],
            mode: cfg.tool_mode,
            catalog: String::new(),
            auto_approve: false,
            endpoint_ready: true,
            mistl_ready: false,
            tx,
            cfg,
        };
        let output = ToolOutput {
            ok: true,
            text: "hi".into(),
        };
        agent.pending_shell.push("echo hi", &output);
        agent.clear();
        assert_eq!(agent.messages, vec![Message::system("system")]);
        assert_eq!(agent.pending_shell.prepend("clean".into()), "clean");
        agent.pending_shell.push("echo hi", &output);
        agent.configure(LlmSettings::from_config(&agent.cfg));
        assert!(agent.messages.is_empty());
        assert_eq!(agent.pending_shell.prepend("clean".into()), "clean");
        let system = agent.system_prompt();
        assert!(system.contains("workspace tools still work") && system.contains("WORKSPACE"));
    }

    #[tokio::test]
    async fn workspace_commands_request_their_specific_approval() {
        let cfg = Config::default();
        let (tx, mut events) = mpsc::unbounded_channel();
        let mut ws = workspace();
        ws.justfile = Some(crate::workspace::Justfile {
            path: "justfile".into(),
            dir: ".".into(),
            default_recipe: None,
            source: String::new(),
            error: None,
            recipes: vec![crate::workspace::Recipe {
                name: "build".into(),
                doc: None,
                params: vec![],
                private: false,
            }],
        });
        let mut agent = Agent {
            llm: LlmClient::new(&cfg).unwrap(),
            toolbox: Toolbox::new(&cfg, ws),
            workspace_prompt: "WORKSPACE".into(),
            pending_shell: PendingShell::default(),
            shell_sequence: 1,
            user_requests: Vec::new(),
            context: compact::Context::new(config::DEFAULT_CONTEXT_WINDOW),
            model_catalog: HashMap::new(),
            messages: Vec::new(),
            mode: cfg.tool_mode,
            catalog: String::new(),
            auto_approve: false,
            endpoint_ready: true,
            mistl_ready: false,
            tx,
            cfg,
        };
        let token = CancellationToken::new();
        for (name, args, expected_title, expected_reason) in [
            (
                "just",
                r#"{"recipe":"build"}"#,
                "just build",
                "runs a justfile recipe",
            ),
            (
                "shell",
                r#"{"command":"echo hi"}"#,
                "$ echo hi",
                "runs a shell command",
            ),
            (
                "process_stop",
                r#"{"id":2}"#,
                "process_stop 2",
                "stops a background process",
            ),
        ] {
            let call = call("test", name, args);
            let run = agent.run_call(&call, &token);
            let refuse = async {
                match events.recv().await.unwrap() {
                    AgentEvent::ApprovalRequest {
                        title,
                        reason,
                        reply,
                    } => {
                        assert_eq!(title, expected_title);
                        assert_eq!(reason, expected_reason);
                        reply.send(Approval::No).unwrap();
                    }
                    event => panic!("unexpected event: {event:?}"),
                }
            };
            let ((title, output), ()) = tokio::join!(run, refuse);
            assert_eq!(title, expected_title);
            assert!(!output.ok && output.text.contains("declined"));
            assert!(events.try_recv().is_err());
        }
        // Both failures return before dispatch, without touching the stubs.
        for (name, args, error) in [
            (
                "just",
                r#"{"recipe":"missing"}"#,
                "available recipes: build",
            ),
            ("mistl", r#"{"args":["status"]}"#, "mistl is unavailable"),
            ("shell", "{bad", "invalid tool arguments JSON"),
        ] {
            let (_, output) = agent.run_call(&call("bad", name, args), &token).await;
            assert!(!output.ok && output.text.contains(error));
            assert!(events.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn startup_failure_leaves_history_empty_for_retry() {
        // A directory cannot be executed, so this never invokes mistl.
        let cfg = Config {
            mistl_bin: std::env::temp_dir().to_string_lossy().into_owned(),
            ..Config::default()
        };
        let (tx, mut events) = mpsc::unbounded_channel();
        let mut agent = Agent {
            llm: LlmClient::new(&cfg).unwrap(),
            workspace_prompt: "WORKSPACE".into(),
            toolbox: Toolbox::new(&cfg, workspace()),
            pending_shell: PendingShell::default(),
            shell_sequence: 1,
            user_requests: Vec::new(),
            context: compact::Context::new(config::DEFAULT_CONTEXT_WINDOW),
            model_catalog: HashMap::new(),
            messages: Vec::new(),
            mode: cfg.tool_mode,
            catalog: String::new(),
            auto_approve: false,
            endpoint_ready: false,
            mistl_ready: false,
            tx,
            cfg,
        };
        for _ in 0..2 {
            agent
                .turn("question".into(), &CancellationToken::new())
                .await;
            assert!(agent.messages.is_empty());
            assert!(
                matches!(events.try_recv().unwrap(), AgentEvent::Error(reason)
                if reason.contains("needs mistl, which was not found"))
            );
            assert!(events.try_recv().is_err());
        }
    }
}
