import type { ReactNode } from 'react';

export interface SlotEntry<P = unknown> {
  id: string;
  order: number;
  render: (props: P) => ReactNode;
}

/**
 * Lightweight client slot registry (ported from dsh-client-ui-slots)
 * so UI surfaces compose declaratively by slot name.
 */
export class SlotRegistry {
  private slots = new Map<string, SlotEntry[]>();

  register<P>(slotName: string, entry: SlotEntry<P>): () => void {
    const list = this.slots.get(slotName) ?? [];
    const next = [...list.filter((e) => e.id !== entry.id), entry as SlotEntry].sort(
      (a, b) => a.order - b.order,
    );
    this.slots.set(slotName, next);
    return () => {
      const cur = this.slots.get(slotName) ?? [];
      this.slots.set(
        slotName,
        cur.filter((e) => e.id !== entry.id),
      );
    };
  }

  entries<P>(slotName: string): SlotEntry<P>[] {
    return (this.slots.get(slotName) ?? []) as SlotEntry<P>[];
  }
}
