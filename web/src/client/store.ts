import type { WebApiClient } from './connection';
import type {
  HostDescribe,
  PendingApproval,
  PendingQuestion,
  ServerRequest,
  SessionEntry,
  SessionSummary,
} from './rpc';

export interface ChatNode {
  id: string;
  kind: 'user' | 'assistant' | 'thinking' | 'tool' | 'system' | 'error';
  content: string;
  toolName?: string;
  toolArgs?: string;
  toolOutput?: string;
  toolStatus?: 'running' | 'done' | 'error';
  durationMs?: number;
}

export interface AppSnapshot {
  connected: boolean;
  loading: boolean;
  error: string | null;
  host: HostDescribe | null;
  sessions: SessionSummary[];
  activeSessionId: string | null;
  nodes: ChatNode[];
  running: boolean;
  statusText: string | null;
  usage: { inputTokens: number; cacheReadTokens: number };
  pendingApprovals: PendingApproval[];
  pendingQuestions: PendingQuestion[];
}

type Listener = () => void;

let nodeSeq = 1;
function nextNodeId(prefix: string): string {
  return `${prefix}_${nodeSeq++}`;
}

/**
 * React-free state controller (ported from dsh SessionManager + ObservableSnapshot).
 * Exposes immutable snapshots for `useSyncExternalStore`.
 */
export class AppStore {
  private client: WebApiClient;
  private listeners = new Set<Listener>();
  private snapshot: AppSnapshot = {
    connected: false,
    loading: true,
    error: null,
    host: null,
    sessions: [],
    activeSessionId: null,
    nodes: [],
    running: false,
    statusText: null,
    usage: { inputTokens: 0, cacheReadTokens: 0 },
    pendingApprovals: [],
    pendingQuestions: [],
  };

  constructor(client: WebApiClient) {
    this.client = client;
    this.client.onStatus((connected) => {
      this.patch({ connected });
    });
    this.client.onMux((frame) => this.handleMuxFrame(frame));
    this.client.onHost((frame) => this.handleHostFrame(frame));
  }

  subscribe = (listener: Listener): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): AppSnapshot => this.snapshot;

  private patch(partial: Partial<AppSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...partial };
    this.listeners.forEach((fn) => fn());
  }

  async boot(): Promise<void> {
    this.patch({ loading: true, error: null });
    try {
      const [host, sessRes] = await Promise.all([
        this.client.callUnary<HostDescribe>('host.describe'),
        this.client.callUnary<{ items: SessionSummary[] }>('session.list'),
      ]);
      const sessions = sessRes.items;
      let activeSessionId = this.snapshot.activeSessionId;
      if (!activeSessionId && sessions.length > 0) {
        activeSessionId = sessions[0].id;
      }
      this.patch({ host, sessions, loading: false });
      if (activeSessionId) {
        await this.selectSession(activeSessionId);
      } else {
        await this.createSession();
      }
    } catch (err) {
      this.patch({
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  async refreshSessions(): Promise<void> {
    const res = await this.client.callUnary<{ items: SessionSummary[] }>('session.list');
    this.patch({ sessions: res.items });
  }

  async createSession(name?: string): Promise<void> {
    const res = await this.client.callUnary<{ session: SessionSummary }>('session.create', {
      name,
    });
    await this.refreshSessions();
    await this.selectSession(res.session.id);
  }

  async selectSession(sessionId: string): Promise<void> {
    const res = await this.client.callUnary<{
      sessionId: string;
      entries: SessionEntry[];
      running: boolean;
    }>('session.history', { sessionId });

    const nodes = this.foldHistory(res.entries);
    let inputTokens = 0;
    let cacheReadTokens = 0;
    for (const e of res.entries) {
      if (e.usage) {
        inputTokens += e.usage.input_tokens;
        cacheReadTokens += e.usage.cache_read_tokens;
      }
    }
    this.patch({
      activeSessionId: sessionId,
      nodes,
      running: res.running,
      statusText: null,
      usage: { inputTokens, cacheReadTokens },
      error: null,
    });
  }

  async renameSession(sessionId: string, name: string): Promise<void> {
    await this.client.callUnary('session.rename', { sessionId, name });
    await this.refreshSessions();
  }

  async forkSession(sessionId: string): Promise<void> {
    const res = await this.client.callUnary<{ sessionId: string }>('session.fork', { sessionId });
    await this.refreshSessions();
    await this.selectSession(res.sessionId);
  }

  async deleteSession(sessionId: string): Promise<void> {
    await this.client.callUnary('session.delete', { sessionId });
    await this.refreshSessions();
    if (this.snapshot.activeSessionId === sessionId) {
      const next = this.snapshot.sessions[0];
      if (next) {
        await this.selectSession(next.id);
      } else {
        await this.createSession();
      }
    }
  }

  async exportSession(format: 'markdown' | 'html'): Promise<string> {
    const sid = this.snapshot.activeSessionId;
    if (!sid) return '';
    const res = await this.client.callUnary<{ content: string }>('session.export', {
      sessionId: sid,
      format,
    });
    return res.content;
  }

  async sendPrompt(prompt: string): Promise<void> {
    const sid = this.snapshot.activeSessionId;
    if (!sid || !prompt.trim()) return;
    this.patch({ running: true, error: null, statusText: 'Thinking…' });
    try {
      await this.client.callUnary('session.prompt', {
        sessionId: sid,
        prompt,
      });
    } catch (err) {
      this.patch({
        running: false,
        statusText: null,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  async cancelTurn(): Promise<void> {
    const sid = this.snapshot.activeSessionId;
    if (!sid) return;
    await this.client.callUnary('session.cancel', { sessionId: sid });
    this.patch({ statusText: 'Cancelling…' });
  }

  async setMode(mode: string): Promise<void> {
    await this.client.callUnary('host.setMode', { mode });
    if (this.snapshot.host) {
      this.patch({ host: { ...this.snapshot.host, activeMode: mode } });
    }
  }

  async setModel(provider: string, model: string): Promise<void> {
    await this.client.callUnary('host.setModel', { provider, model });
    if (this.snapshot.host) {
      this.patch({ host: { ...this.snapshot.host, provider, model } });
    }
  }

  async setThinking(thinking: string): Promise<void> {
    await this.client.callUnary('host.setThinking', { thinking });
    if (this.snapshot.host) {
      this.patch({ host: { ...this.snapshot.host, thinking } });
    }
  }

  async setYolo(yolo: boolean): Promise<void> {
    await this.client.callUnary('host.setYolo', { yolo });
    if (this.snapshot.host) {
      this.patch({ host: { ...this.snapshot.host, yolo } });
    }
  }

  async togglePlugin(id: string, enabled: boolean): Promise<void> {
    await this.client.callUnary('host.setPlugin', { id, enabled });
    const host = await this.client.callUnary<HostDescribe>('host.describe');
    this.patch({ host });
  }

  async saveApiKey(provider: string, apiKey: string): Promise<void> {
    await this.client.callUnary('host.saveApiKey', { provider, apiKey });
    const host = await this.client.callUnary<HostDescribe>('host.describe');
    this.patch({ host });
  }

  async answerApproval(
    rpcId: string,
    choice: 'allow_once' | 'allow_session' | 'allow_yolo' | 'deny',
  ): Promise<void> {
    await this.client.respond(rpcId, { choice });
    this.patch({
      pendingApprovals: this.snapshot.pendingApprovals.filter((a) => a.rpcId !== rpcId),
    });
  }

  async answerQuestion(rpcId: string, answer: string): Promise<void> {
    await this.client.respond(rpcId, { answer });
    this.patch({
      pendingQuestions: this.snapshot.pendingQuestions.filter((q) => q.rpcId !== rpcId),
    });
  }

  private foldHistory(entries: SessionEntry[]): ChatNode[] {
    const out: ChatNode[] = [];
    const toolMap = new Map<string, ChatNode>();
    for (const e of entries) {
      if (e.kind === 'message') {
        if (e.role === 'user') {
          out.push({ id: e.id, kind: 'user', content: e.content });
        } else if (e.role === 'assistant' && e.content.trim()) {
          out.push({ id: e.id, kind: 'assistant', content: e.content });
        } else if (e.role === 'system') {
          out.push({ id: e.id, kind: 'system', content: e.content });
        }
      } else if (e.kind === 'tool_call') {
        const node: ChatNode = {
          id: e.tool_call_id ?? e.id,
          kind: 'tool',
          content: '',
          toolName: e.tool_name ?? 'tool',
          toolArgs: e.content,
          toolStatus: 'done',
        };
        if (e.tool_call_id) toolMap.set(e.tool_call_id, node);
        out.push(node);
      } else if (e.kind === 'tool_result') {
        const existing = e.tool_call_id ? toolMap.get(e.tool_call_id) : undefined;
        if (existing) {
          existing.toolOutput = e.content;
        } else {
          out.push({
            id: e.id,
            kind: 'tool',
            content: '',
            toolName: e.tool_name ?? 'tool',
            toolOutput: e.content,
            toolStatus: 'done',
          });
        }
      } else if (e.kind === 'compaction_summary') {
        out.push({ id: e.id, kind: 'system', content: `[Compaction] ${e.content}` });
      }
    }
    return out;
  }

  private handleHostFrame(frame: ServerRequest): void {
    if (frame.method === 'host/agent-error') {
      const msg = String(frame.payload.message ?? 'Agent error');
      this.patch({ error: msg, running: false, statusText: null });
    } else if (frame.method === 'host/session-created') {
      void this.refreshSessions();
    }
  }

  private handleMuxFrame(frame: ServerRequest): void {
    const p = frame.payload;
    if (frame.method === 'approval/requested') {
      const item: PendingApproval = {
        rpcId: frame.rpcId,
        sessionId: String(p.sessionId ?? ''),
        toolName: String(p.toolName ?? 'tool'),
        command: p.command ? String(p.command) : null,
        targetPath: p.targetPath ? String(p.targetPath) : null,
        reason: String(p.reason ?? 'Tool requires approval'),
      };
      if (!this.snapshot.pendingApprovals.some((a) => a.rpcId === item.rpcId)) {
        this.patch({ pendingApprovals: [...this.snapshot.pendingApprovals, item] });
      }
      return;
    }
    if (frame.method === 'approval/resolved') {
      const id = String(p.rpcId ?? '');
      this.patch({
        pendingApprovals: this.snapshot.pendingApprovals.filter((a) => a.rpcId !== id),
      });
      return;
    }
    if (frame.method === 'question/requested') {
      const item: PendingQuestion = {
        rpcId: frame.rpcId,
        sessionId: String(p.sessionId ?? ''),
        question: p.question,
      };
      if (!this.snapshot.pendingQuestions.some((q) => q.rpcId === item.rpcId)) {
        this.patch({ pendingQuestions: [...this.snapshot.pendingQuestions, item] });
      }
      return;
    }
    if (frame.method === 'question/resolved') {
      const id = String(p.rpcId ?? '');
      this.patch({
        pendingQuestions: this.snapshot.pendingQuestions.filter((q) => q.rpcId !== id),
      });
      return;
    }
    if (frame.method !== 'session/event') return;

    const sid = String(p.sessionId ?? '');
    if (sid !== this.snapshot.activeSessionId) return;
    const ev = p.event as Record<string, unknown> | undefined;
    if (!ev) return;

    const type = String(ev.type ?? '');
    const nodes = [...this.snapshot.nodes];

    if (type === 'user_message') {
      nodes.push({ id: nextNodeId('usr'), kind: 'user', content: String(ev.content ?? '') });
      this.patch({ nodes, running: true });
    } else if (type === 'status') {
      this.patch({ statusText: String(ev.text ?? '') });
    } else if (type === 'thinking_delta') {
      const delta = String(ev.delta ?? '');
      const last = nodes[nodes.length - 1];
      if (last && last.kind === 'thinking') {
        nodes[nodes.length - 1] = { ...last, content: last.content + delta };
      } else {
        nodes.push({ id: nextNodeId('thk'), kind: 'thinking', content: delta });
      }
      this.patch({ nodes });
    } else if (type === 'text_delta') {
      const delta = String(ev.delta ?? '');
      const last = nodes[nodes.length - 1];
      if (last && last.kind === 'assistant') {
        nodes[nodes.length - 1] = { ...last, content: last.content + delta };
      } else {
        nodes.push({ id: nextNodeId('ast'), kind: 'assistant', content: delta });
      }
      this.patch({ nodes, statusText: null });
    } else if (type === 'tool_call_start') {
      nodes.push({
        id: String(ev.id ?? nextNodeId('tc')),
        kind: 'tool',
        content: '',
        toolName: String(ev.name ?? 'tool'),
        toolArgs: String(ev.args_json ?? ''),
        toolStatus: 'running',
      });
      this.patch({ nodes, statusText: `Running ${String(ev.name ?? 'tool')}…` });
    } else if (type === 'tool_call_end') {
      const id = String(ev.id ?? '');
      const idx = nodes.findIndex((n) => n.kind === 'tool' && n.id === id);
      if (idx >= 0) {
        nodes[idx] = {
          ...nodes[idx],
          toolOutput: String(ev.output ?? ''),
          toolStatus: ev.is_error ? 'error' : 'done',
          durationMs: Number(ev.duration_ms ?? 0),
        };
      }
      this.patch({ nodes, statusText: null });
    } else if (type === 'turn_usage') {
      this.patch({
        usage: {
          inputTokens: this.snapshot.usage.inputTokens + Number(ev.input_tokens ?? 0),
          cacheReadTokens: this.snapshot.usage.cacheReadTokens + Number(ev.cache_read_tokens ?? 0),
        },
      });
    } else if (type === 'turn_end') {
      this.patch({ running: false, statusText: null });
      void this.refreshSessions();
    } else if (type === 'turn_error') {
      nodes.push({ id: nextNodeId('err'), kind: 'error', content: String(ev.message ?? 'Error') });
      this.patch({ nodes, running: false, statusText: null });
      void this.refreshSessions();
    }
  }
}
