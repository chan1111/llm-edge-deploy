"""Inspect an ExecuTorch .pte program's partition structure without running it.

Counts, per execution plan (method): delegated subgraphs by backend id,
portable kernel-call instructions by operator, and delegate-call instructions.
This measures what is *outside* the delegates; the ops inside a delegate
subgraph are not visible in the .pte (they are compiled into delegate data),
so pair this with the export log's delegated/non-delegated node table when
available.

Usage: python bench/pte_inspect.py model.pte [more.pte ...]
"""
import collections
import hashlib
import json
import os
import sys


def inspect(path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    with open(path, "rb") as f:
        data = f.read()
    pte = deserialize_pte_binary(data)
    plans = []
    for plan in pte.program.execution_plan:
        delegate_ids = collections.Counter(d.id for d in plan.delegates)
        kernel_ops = collections.Counter()
        delegate_calls = 0
        other_instr = collections.Counter()
        for chain in plan.chains:
            for instr in chain.instructions:
                args = instr.instr_args
                kind = type(args).__name__
                if kind == "KernelCall":
                    op = plan.operators[args.op_index]
                    kernel_ops[f"{op.name}.{op.overload}"] += 1
                elif kind == "DelegateCall":
                    delegate_calls += 1
                else:
                    other_instr[kind] += 1
        plans.append({
            "name": plan.name,
            "delegated_subgraphs": len(plan.delegates),
            "delegate_backends": dict(delegate_ids),
            "delegate_calls": delegate_calls,
            "portable_kernel_calls": sum(kernel_ops.values()),
            "portable_ops": dict(kernel_ops.most_common()),
            "other_instructions": dict(other_instr),
            "non_const_buffer_sizes": list(plan.non_const_buffer_sizes),
        })
    return {
        "file": os.path.basename(path),
        "file_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "plans": plans,
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(inspect(p), indent=2))
