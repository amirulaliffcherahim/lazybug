export interface ClientRequest<P = unknown> {
  type: 'client-request';
  rpcId: string;
  method: string;
  payload: P;
}

export interface RpcError {
  code: 'bad-request' | 'not-found' | 'conflict' | 'unauthorized' | 'internal';
  message: string;
  details: Record<string, unknown>;
}

export type RpcResult<T = unknown> =
  | { ok: true; value: T }
  | { ok: false; error: RpcError };

export interface ServerResponse<T = unknown> {
  type: 'server-response';
  rpcId: string;
  result: RpcResult<T>;
}

export interface ServerRequest<P = Record<string, unknown>> {
  type: 'server-request';
  rpcId: string;
  method: string;
  payload: P;
}

export interface ClientResponse<R = unknown> {
  type: 'client-response';
  rpcId: string;
  result: R;
}

export type RpcReceipt =
  | { accepted: true }
  | { accepted: false; reason: 'not-pending' | 'bad-response' };

export interface ModeWorkflowInfo {
  id: string;
  label: string;
  description: string;
  prompt_template: string;
}

export interface ModeProfile {
  id: string;
  label: string;
  description: string;
  scope: string;
  surface: string;
  allowed_tools?: string[];
  default_model?: string;
  default_thinking?: string;
  workflows: ModeWorkflowInfo[];
}

export interface PluginDescriptor {
  id: string;
  name: string;
  version: string;
  description: string;
  origin:
    | { kind: 'builtin' }
    | { kind: 'rust' }
    | { kind: 'python_extension'; path: string };
  capabilities: string[];
  dependencies: string[];
  enabled: boolean;
  state:
    | { status: 'registered' }
    | { status: 'active' }
    | { status: 'disabled' }
    | { status: 'failed'; error: string };
}

export interface ModelInfo {
  provider: string;
  id: string;
  name: string;
  contextWindow: number;
  exhausted: boolean;
}

export interface ProviderAuthInfo {
  authenticated?: boolean;
  source?: string;
}

export interface HostDescribe {
  version: string;
  cwd: string;
  repoName: string;
  gitBranch: string | null;
  provider: string;
  model: string;
  thinking: string;
  yolo: boolean;
  activeMode: string;
  modes: ModeProfile[];
  plugins: PluginDescriptor[];
  bootOrder: string[];
  auth: Record<string, ProviderAuthInfo>;
  models: ModelInfo[];
}

export interface SessionSummary {
  id: string;
  name: string | null;
  preview: string;
  entryCount: number;
  updatedAt: number;
  running: boolean;
}

export interface SessionEntry {
  id: string;
  parent_id: string | null;
  kind: string;
  role: string;
  content: string;
  timestamp?: number;
  tool_call_id?: string;
  tool_name?: string;
  usage?: {
    input_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
    output_tokens: number;
    reasoning_tokens?: number;
  };
}

export interface PendingApproval {
  rpcId: string;
  sessionId: string;
  toolName: string;
  command?: string | null;
  targetPath?: string | null;
  reason: string;
}

export interface PendingQuestion {
  rpcId: string;
  sessionId: string;
  question: unknown;
}
