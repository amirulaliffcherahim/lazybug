import type {
  ClientRequest,
  ClientResponse,
  RpcReceipt,
  ServerRequest,
  ServerResponse,
} from './rpc';

let clientSeq = 1;
function mintClientRpcId(): string {
  return `cli_${Date.now().toString(36)}_${clientSeq++}`;
}

export type FrameListener = (frame: ServerRequest) => void;
export type StatusListener = (connected: boolean) => void;

/**
 * Channel-independent RPC client base class (ported from dsh AbstractApiClient).
 * Swapping transport (e.g. Tauri IPC carrier) overrides only `doFetch` and stream attachment.
 */
export abstract class AbstractApiClient {
  protected abstract doFetch(path: string, body: unknown): Promise<Response>;

  async callUnary<T = unknown, P = Record<string, unknown>>(
    method: string,
    payload: P = {} as P,
  ): Promise<T> {
    const rpcId = mintClientRpcId();
    const envelope: ClientRequest<P> = {
      type: 'client-request',
      rpcId,
      method,
      payload,
    };
    const res = await this.doFetch(`/api/${method}`, envelope);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} calling ${method}`);
    }
    const body = (await res.json()) as ServerResponse<T>;
    if (body.rpcId !== rpcId) {
      throw new Error(`RPC id mismatch: expected ${rpcId}, got ${body.rpcId}`);
    }
    if (!body.result.ok) {
      throw new Error(`${body.result.error.code}: ${body.result.error.message}`);
    }
    return body.result.value;
  }

  async respond(rpcId: string, result: unknown): Promise<RpcReceipt> {
    const envelope: ClientResponse = {
      type: 'client-response',
      rpcId,
      result,
    };
    const res = await this.doFetch('/api/respond', envelope);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} sending respond`);
    }
    return (await res.json()) as RpcReceipt;
  }
}

export class WebApiClient extends AbstractApiClient {
  private muxWs: WebSocket | null = null;
  private hostWs: WebSocket | null = null;
  private muxListeners = new Set<FrameListener>();
  private hostListeners = new Set<FrameListener>();
  private statusListeners = new Set<StatusListener>();
  private disposed = false;

  protected doFetch(path: string, body: unknown): Promise<Response> {
    return fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  }

  connect(): void {
    this.disposed = false;
    this.openSocket('mux');
    this.openSocket('host');
  }

  dispose(): void {
    this.disposed = true;
    this.muxWs?.close();
    this.hostWs?.close();
    this.muxWs = null;
    this.hostWs = null;
  }

  onMux(listener: FrameListener): () => void {
    this.muxListeners.add(listener);
    return () => this.muxListeners.delete(listener);
  }

  onHost(listener: FrameListener): () => void {
    this.hostListeners.add(listener);
    return () => this.hostListeners.delete(listener);
  }

  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  private openSocket(channel: 'mux' | 'host'): void {
    if (this.disposed) return;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/api/events.${channel}`;
    const ws = new WebSocket(url);

    if (channel === 'mux') {
      this.muxWs = ws;
    } else {
      this.hostWs = ws;
    }

    ws.onopen = () => {
      if (channel === 'mux') {
        this.statusListeners.forEach((fn) => fn(true));
      }
    };

    ws.onmessage = (ev) => {
      try {
        const frame = JSON.parse(String(ev.data)) as ServerRequest;
        const target = channel === 'mux' ? this.muxListeners : this.hostListeners;
        target.forEach((fn) => fn(frame));
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onclose = () => {
      if (channel === 'mux') {
        this.statusListeners.forEach((fn) => fn(false));
      }
      if (!this.disposed) {
        window.setTimeout(() => this.openSocket(channel), 1500);
      }
    };
  }
}
