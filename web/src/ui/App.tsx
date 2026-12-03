import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { WebApiClient } from '../client/connection';
import { AppStore, type ChatNode } from '../client/store';
import type { PendingApproval, PendingQuestion } from '../client/rpc';

function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function ToolCard({ node }: { node: ChatNode }) {
  const [open, setOpen] = useState(node.toolStatus === 'running' || node.toolStatus === 'error');
  const badge =
    node.toolStatus === 'running'
      ? 'running'
      : node.toolStatus === 'error'
        ? 'error'
        : node.durationMs
          ? `${node.durationMs}ms`
          : 'ok';

  return (
    <div className={`tool-card status-${node.toolStatus ?? 'done'}`}>
      <button type="button" className="tool-card-header" onClick={() => setOpen((v) => !v)}>
        <span className="tool-dot" />
        <span className="tool-name">{node.toolName ?? 'tool'}</span>
        <span className="tool-badge">{badge}</span>
        <span className="tool-chevron">{open ? '▾' : '▸'}</span>
      </button>
      {open && (
        <div className="tool-card-body">
          {node.toolArgs && (
            <div className="tool-section">
              <div className="tool-label">Arguments</div>
              <pre>{node.toolArgs}</pre>
            </div>
          )}
          {node.toolOutput !== undefined && (
            <div className="tool-section">
              <div className="tool-label">Output</div>
              <pre>{node.toolOutput || '(empty)'}</pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ApprovalCard({
  item,
  onAnswer,
}: {
  item: PendingApproval;
  onAnswer: (rpcId: string, choice: 'allow_once' | 'allow_session' | 'allow_yolo' | 'deny') => void;
}) {
  return (
    <div className="interaction-card approval">
      <div className="interaction-title">Approval Required · {item.toolName}</div>
      <div className="interaction-reason">{item.reason}</div>
      {item.command && <pre className="interaction-code">{item.command}</pre>}
      {item.targetPath && <div className="interaction-meta">Path: {item.targetPath}</div>}
      <div className="interaction-actions">
        <button className="btn primary" onClick={() => onAnswer(item.rpcId, 'allow_once')}>
          Allow Once
        </button>
        <button className="btn" onClick={() => onAnswer(item.rpcId, 'allow_session')}>
          Allow Session
        </button>
        <button className="btn" onClick={() => onAnswer(item.rpcId, 'allow_yolo')}>
          Allow All (Yolo)
        </button>
        <button className="btn danger" onClick={() => onAnswer(item.rpcId, 'deny')}>
          Deny
        </button>
      </div>
    </div>
  );
}

function QuestionCard({
  item,
  onAnswer,
}: {
  item: PendingQuestion;
  onAnswer: (rpcId: string, answer: string) => void;
}) {
  const [reply, setReply] = useState('');
  const label =
    typeof item.question === 'string'
      ? item.question
      : JSON.stringify(item.question, null, 2);

  return (
    <div className="interaction-card question">
      <div className="interaction-title">Agent Question</div>
      <pre className="interaction-code">{label}</pre>
      <div className="question-row">
        <input
          value={reply}
          onChange={(e) => setReply(e.target.value)}
          placeholder="Type your response..."
          onKeyDown={(e) => {
            if (e.key === 'Enter' && reply.trim()) {
              onAnswer(item.rpcId, reply.trim());
            }
          }}
        />
        <button
          className="btn primary"
          disabled={!reply.trim()}
          onClick={() => onAnswer(item.rpcId, reply.trim())}
        >
          Send
        </button>
      </div>
    </div>
  );
}

export function App() {
  const { client, store } = useMemo(() => {
    const c = new WebApiClient();
    const s = new AppStore(c);
    return { client: c, store: s };
  }, []);

  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const [draft, setDraft] = useState('');
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<'plugins' | 'mode' | 'auth'>('plugins');
  const [apiKeyProvider, setApiKeyProvider] = useState('deepseek');
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [search, setSearch] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    client.connect();
    void store.boot();
    return () => client.dispose();
  }, [client, store]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [snap.nodes.length, snap.pendingApprovals.length, snap.pendingQuestions.length]);

  const activeModeObj = snap.host?.modes.find((m) => m.id === snap.host?.activeMode);
  const filteredSessions = snap.sessions.filter((s) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      s.id.toLowerCase().includes(q) ||
      (s.name ?? '').toLowerCase().includes(q) ||
      s.preview.toLowerCase().includes(q)
    );
  });

  const handleSubmit = () => {
    const text = draft.trim();
    if (!text || snap.running) return;
    setDraft('');
    void store.sendPrompt(text);
  };

  const handleExport = async (format: 'markdown' | 'html') => {
    const content = await store.exportSession(format);
    if (!content) return;
    const blob = new Blob([content], {
      type: format === 'html' ? 'text/html' : 'text/markdown',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${snap.activeSessionId ?? 'session'}.${format === 'html' ? 'html' : 'md'}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const sessionApprovals = snap.pendingApprovals.filter(
    (a) => a.sessionId === snap.activeSessionId,
  );
  const sessionQuestions = snap.pendingQuestions.filter(
    (q) => q.sessionId === snap.activeSessionId,
  );

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <span className="brand-mark">LB</span>
          <div>
            <div className="brand-name">lazybug</div>
            <div className="brand-sub">
              {snap.host?.repoName ?? 'workspace'}
              {snap.host?.gitBranch ? ` · ${snap.host.gitBranch}` : ''}
            </div>
          </div>
        </div>

        <div className="sidebar-actions">
          <button className="btn primary full" onClick={() => void store.createSession()}>
            + New Session
          </button>
          <input
            className="search-input"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter sessions..."
          />
        </div>

        <div className="session-list">
          {filteredSessions.map((s) => (
            <div
              key={s.id}
              className={`session-item ${s.id === snap.activeSessionId ? 'active' : ''}`}
              onClick={() => void store.selectSession(s.id)}
            >
              <div className="session-title-row">
                <span className="session-title">{s.name || s.id}</span>
                {s.running && <span className="pill running">live</span>}
              </div>
              <div className="session-preview">{s.preview || 'Empty session'}</div>
              <div className="session-meta">
                <span>{s.entryCount} entries</span>
                <div className="session-row-btns" onClick={(e) => e.stopPropagation()}>
                  <button
                    title="Fork session"
                    onClick={() => void store.forkSession(s.id)}
                  >
                    Fork
                  </button>
                  <button
                    title="Delete session"
                    onClick={() => void store.deleteSession(s.id)}
                  >
                    Del
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="topbar-left">
            <label className="control-group">
              <span>Mode</span>
              <select
                value={snap.host?.activeMode ?? 'normal'}
                onChange={(e) => void store.setMode(e.target.value)}
              >
                {(snap.host?.modes ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} ({m.scope})
                  </option>
                ))}
              </select>
            </label>

            <label className="control-group">
              <span>Model</span>
              <select
                value={`${snap.host?.provider ?? ''}/${snap.host?.model ?? ''}`}
                onChange={(e) => {
                  const [prov, ...rest] = e.target.value.split('/');
                  if (prov && rest.length) {
                    void store.setModel(prov, rest.join('/'));
                  }
                }}
              >
                {snap.host &&
                  !snap.host.models.some(
                    (m) => m.provider === snap.host?.provider && m.id === snap.host?.model,
                  ) && (
                    <option value={`${snap.host.provider}/${snap.host.model}`}>
                      {snap.host.provider}/{snap.host.model}
                    </option>
                  )}
                {(snap.host?.models ?? []).map((m) => (
                  <option key={`${m.provider}/${m.id}`} value={`${m.provider}/${m.id}`}>
                    {m.provider}/{m.id}
                    {m.exhausted ? ' (quota)' : ''}
                  </option>
                ))}
              </select>
            </label>

            <label className="control-group">
              <span>Thinking</span>
              <select
                value={snap.host?.thinking ?? 'medium'}
                onChange={(e) => void store.setThinking(e.target.value)}
              >
                {['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'].map((lvl) => (
                  <option key={lvl} value={lvl}>
                    {lvl}
                  </option>
                ))}
              </select>
            </label>

            <label className="yolo-toggle">
              <input
                type="checkbox"
                checked={snap.host?.yolo ?? false}
                onChange={(e) => void store.setYolo(e.target.checked)}
              />
              <span>Auto-approve</span>
            </label>
          </div>

          <div className="topbar-right">
            <span className="token-pill" title="Session token usage">
              in {formatTokens(snap.usage.inputTokens)} · cache{' '}
              {formatTokens(snap.usage.cacheReadTokens)}
            </span>
            <span className={`conn-dot ${snap.connected ? 'ok' : 'down'}`} />
            <button
              className="btn ghost"
              onClick={() => setInspectorOpen((v) => !v)}
            >
              {inspectorOpen ? 'Hide Inspector' : 'Inspector'}
            </button>
          </div>
        </header>

        {snap.error && <div className="banner error">{snap.error}</div>}

        <div className="transcript">
          {snap.nodes.length === 0 && !snap.loading && (
            <div className="empty-state">
              <h2>{activeModeObj?.id.toUpperCase() ?? 'NORMAL'} Mode</h2>
              <p>{activeModeObj?.description ?? 'Rust app harness + Python provider backbone.'}</p>
              {activeModeObj && activeModeObj.workflows.length > 0 && (
                <div className="workflow-grid">
                  {activeModeObj.workflows.map((wf) => (
                    <button
                      key={wf.id}
                      className="workflow-card"
                      onClick={() => setDraft(wf.prompt_template)}
                    >
                      <div className="workflow-title">{wf.label}</div>
                      <div className="workflow-desc">{wf.description}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {snap.nodes.map((node) => {
            if (node.kind === 'tool') {
              return <ToolCard key={node.id} node={node} />;
            }
            if (node.kind === 'thinking') {
              return (
                <details key={node.id} className="thinking-block">
                  <summary>Thinking</summary>
                  <pre>{node.content}</pre>
                </details>
              );
            }
            return (
              <div key={node.id} className={`msg msg-${node.kind}`}>
                <div className="msg-role">{node.kind}</div>
                <div className="msg-body">{node.content}</div>
              </div>
            );
          })}

          {sessionApprovals.map((item) => (
            <ApprovalCard
              key={item.rpcId}
              item={item}
              onAnswer={(id, choice) => void store.answerApproval(id, choice)}
            />
          ))}

          {sessionQuestions.map((item) => (
            <QuestionCard
              key={item.rpcId}
              item={item}
              onAnswer={(id, answer) => void store.answerQuestion(id, answer)}
            />
          ))}

          {snap.statusText && <div className="status-line">{snap.statusText}</div>}
          <div ref={bottomRef} />
        </div>

        <footer className="composer">
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={`Message lazybug (${snap.host?.activeMode ?? 'normal'} mode)... Ctrl+Enter to send`}
            rows={3}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                handleSubmit();
              }
            }}
          />
          <div className="composer-bar">
            <span className="composer-hint">{snap.host?.cwd}</span>
            <div className="composer-btns">
              {snap.running ? (
                <button className="btn danger" onClick={() => void store.cancelTurn()}>
                  Stop
                </button>
              ) : (
                <button
                  className="btn primary"
                  disabled={!draft.trim()}
                  onClick={handleSubmit}
                >
                  Send
                </button>
              )}
            </div>
          </div>
        </footer>
      </main>

      {inspectorOpen && (
        <aside className="inspector">
          <div className="inspector-tabs">
            <button
              className={inspectorTab === 'plugins' ? 'active' : ''}
              onClick={() => setInspectorTab('plugins')}
            >
              Plugins
            </button>
            <button
              className={inspectorTab === 'mode' ? 'active' : ''}
              onClick={() => setInspectorTab('mode')}
            >
              Mode
            </button>
            <button
              className={inspectorTab === 'auth' ? 'active' : ''}
              onClick={() => setInspectorTab('auth')}
            >
              Auth
            </button>
          </div>

          <div className="inspector-body">
            {inspectorTab === 'plugins' && (
              <div className="plugin-list">
                {(snap.host?.plugins ?? []).map((p) => (
                  <div key={p.id} className="plugin-card">
                    <div className="plugin-row">
                      <div>
                        <div className="plugin-name">{p.name}</div>
                        <div className="plugin-id">
                          {p.id} · {p.origin.kind}
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={p.enabled}
                        onChange={(e) => void store.togglePlugin(p.id, e.target.checked)}
                      />
                    </div>
                    <div className="plugin-desc">{p.description}</div>
                  </div>
                ))}
              </div>
            )}

            {inspectorTab === 'mode' && activeModeObj && (
              <div className="mode-panel">
                <h3>{activeModeObj.id}</h3>
                <p className="muted">{activeModeObj.description}</p>
                <div className="kv">
                  <span>Scope</span>
                  <strong>{activeModeObj.scope}</strong>
                </div>
                <div className="kv">
                  <span>Tools</span>
                  <strong>
                    {activeModeObj.allowed_tools
                      ? activeModeObj.allowed_tools.join(', ')
                      : 'all enabled'}
                  </strong>
                </div>
                <div className="export-row">
                  <button className="btn" onClick={() => void handleExport('markdown')}>
                    Export .md
                  </button>
                  <button className="btn" onClick={() => void handleExport('html')}>
                    Export .html
                  </button>
                </div>
              </div>
            )}

            {inspectorTab === 'auth' && (
              <div className="auth-panel">
                {Object.entries(snap.host?.auth ?? {}).map(([prov, info]) => (
                  <div key={prov} className="kv">
                    <span>{prov}</span>
                    <strong className={info.authenticated ? 'ok-text' : 'muted'}>
                      {info.authenticated ? `connected (${info.source ?? 'ok'})` : 'not connected'}
                    </strong>
                  </div>
                ))}
                <hr />
                <div className="api-key-form">
                  <label>Save Provider API Key</label>
                  <select
                    value={apiKeyProvider}
                    onChange={(e) => setApiKeyProvider(e.target.value)}
                  >
                    <option value="deepseek">deepseek</option>
                    <option value="vibe">vibe</option>
                    <option value="agy">agy</option>
                  </select>
                  <input
                    type="password"
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder="sk-..."
                  />
                  <button
                    className="btn primary"
                    disabled={!apiKeyInput.trim()}
                    onClick={() => {
                      const key = apiKeyInput.trim();
                      setApiKeyInput('');
                      void store.saveApiKey(apiKeyProvider, key);
                    }}
                  >
                    Save Key
                  </button>
                </div>
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
