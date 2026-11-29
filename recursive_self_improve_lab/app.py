from __future__ import annotations

import ast
import concurrent.futures
import difflib
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Recursive Self-Improving Agent Lab",
    page_icon="🧬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 1. Benchmark Evaluation Harness (10 Algorithmic & Logic Tasks)
# ---------------------------------------------------------------------------
BENCHMARK_TASKS: list[dict[str, Any]] = [
    {
        "id": "two_sum_sorted",
        "name": "Two Sum (Target Pair)",
        "input": {"nums": [2, 7, 11, 15, 23, 31], "target": 26},
        "expected": [2, 3],
    },
    {
        "id": "max_subarray",
        "name": "Max Contiguous Subarray",
        "input": {"nums": [-2, 1, -3, 4, -1, 2, 1, -5, 4]},
        "expected": 6,
    },
    {
        "id": "longest_unique_substr",
        "name": "Longest Unique Substring",
        "input": {"s": "abcabcbbxyzabcd"},
        "expected": 6,
    },
    {
        "id": "valid_parentheses",
        "name": "Balanced Brackets Validator",
        "input": {"s": "{[()()]}[{}]"},
        "expected": True,
    },
    {
        "id": "merge_intervals",
        "name": "Merge Overlapping Intervals",
        "input": {"intervals": [[1, 3], [2, 6], [8, 10], [15, 18]]},
        "expected": [[1, 6], [8, 10], [15, 18]],
    },
    {
        "id": "binary_search_peak",
        "name": "Find Peak Element Index",
        "input": {"nums": [1, 3, 8, 12, 4, 2]},
        "expected": 3,
    },
    {
        "id": "coin_change_min",
        "name": "Minimum Coin Change",
        "input": {"coins": [1, 3, 4], "amount": 6},
        "expected": 2,
    },
    {
        "id": "top_k_frequent",
        "name": "Top-K Frequent Elements",
        "input": {"nums": [4, 1, -1, 2, -1, 2, 3, 2, 4, 4, 4], "k": 2},
        "expected": [4, 2],
    },
    {
        "id": "edit_distance",
        "name": "Levenshtein Edit Distance",
        "input": {"a": "intention", "b": "execution"},
        "expected": 5,
    },
    {
        "id": "next_greater",
        "name": "Next Greater Element",
        "input": {"nums": [2, 1, 2, 4, 3]},
        "expected": [4, 2, 4, -1, -1],
    },
]

# Naive Baseline v1 (only solves 3/10 tasks cleanly; O(N^2) / incomplete heuristics)
BASELINE_V1_CODE = '''def solve(task_id, payload):
    if task_id == "two_sum_sorted":
        nums, target = payload["nums"], payload["target"]
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []
    if task_id == "max_subarray":
        nums = payload["nums"]
        best = nums[0]
        for i in range(len(nums)):
            for j in range(i, len(nums)):
                s = sum(nums[i:j + 1])
                if s > best:
                    best = s
        return best
    if task_id == "valid_parentheses":
        s = payload["s"]
        return s.count("(") == s.count(")") and s.count("[") == s.count("]")
    return None
'''

# Evolutionary Mutation Pool (atomic algorithmic upgrades that can be composed into champion code)
MUTATION_BLOCKS: dict[str, tuple[str, str]] = {
    "two_sum_hashmap": (
        "Upgrade two_sum_sorted to O(N) hash-map lookup",
        '''    if task_id == "two_sum_sorted":
        nums, target = payload["nums"], payload["target"]
        seen = {}
        for i, v in enumerate(nums):
            if target - v in seen:
                return [seen[target - v], i]
            seen[v] = i
        return []''',
    ),
    "max_subarray_kadane": (
        "Upgrade max_subarray from O(N^2) to O(N) Kadane's algorithm",
        '''    if task_id == "max_subarray":
        nums = payload["nums"]
        cur = best = nums[0]
        for v in nums[1:]:
            cur = max(v, cur + v)
            best = max(best, cur)
        return best''',
    ),
    "sliding_window_substr": (
        "Add O(N) sliding window for longest_unique_substr",
        '''    if task_id == "longest_unique_substr":
        s = payload["s"]
        last = {}
        left = best = 0
        for right, ch in enumerate(s):
            if ch in last and last[ch] >= left:
                left = last[ch] + 1
            last[ch] = right
            best = max(best, right - left + 1)
        return best''',
    ),
    "stack_parentheses": (
        "Upgrade valid_parentheses to LIFO stack validator",
        '''    if task_id == "valid_parentheses":
        pairs = {")": "(", "]": "[", "}": "{"}
        stack = []
        for ch in payload["s"]:
            if ch in "([{":
                stack.append(ch)
            elif ch in pairs:
                if not stack or stack.pop() != pairs[ch]:
                    return False
        return len(stack) == 0''',
    ),
    "sort_merge_intervals": (
        "Add O(N log N) interval sort & merge",
        '''    if task_id == "merge_intervals":
        ivs = sorted(payload["intervals"], key=lambda x: x[0])
        merged = [ivs[0][:]]
        for s, e in ivs[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return merged''',
    ),
    "binary_search_peak": (
        "Add O(log N) binary search for peak element",
        '''    if task_id == "binary_search_peak":
        nums = payload["nums"]
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < nums[mid + 1]:
                lo = mid + 1
            else:
                hi = mid
        return lo''',
    ),
    "dp_coin_change": (
        "Add bottom-up DP for minimum coin change",
        '''    if task_id == "coin_change_min":
        coins, amount = payload["coins"], payload["amount"]
        dp = [amount + 1] * (amount + 1)
        dp[0] = 0
        for a in range(1, amount + 1):
            for c in coins:
                if c <= a:
                    dp[a] = min(dp[a], dp[a - c] + 1)
        return dp[amount] if dp[amount] <= amount else -1''',
    ),
    "freq_top_k": (
        "Add frequency map + sort for top_k_frequent",
        '''    if task_id == "top_k_frequent":
        counts = {}
        for v in payload["nums"]:
            counts[v] = counts.get(v, 0) + 1
        ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        return [k for k, _ in ordered[:payload["k"]]]''',
    ),
    "dp_edit_distance": (
        "Add 2D DP for Levenshtein edit_distance",
        '''    if task_id == "edit_distance":
        a, b = payload["a"], payload["b"]
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return dp[m][n]''',
    ),
    "monotonic_next_greater": (
        "Add O(N) monotonic stack for next_greater",
        '''    if task_id == "next_greater":
        nums = payload["nums"]
        res = [-1] * len(nums)
        stack = []
        for i, v in enumerate(nums):
            while stack and nums[stack[-1]] < v:
                res[stack.pop()] = v
            stack.append(i)
        return res''',
    ),
}


# ---------------------------------------------------------------------------
# 2. Isolated AST Safety Check & Evaluation Harness
# ---------------------------------------------------------------------------
FORBIDDEN_NAMES = {"eval", "exec", "open", "__import__", "compile", "globals", "locals", "getattr", "setattr"}


def validate_code_ast(code: str) -> tuple[bool, str]:
    """Reject imports and unsafe built-ins using Python AST inspection."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "Blocked: import statements are forbidden in candidate strategies."
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"Blocked: forbidden identifier '{node.id}'."
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Blocked: dunder attribute '{node.attr}'."
    return True, "AST_SAFE"


def _run_candidate_in_sandbox(code: str) -> dict[str, Any]:
    safe, reason = validate_code_ast(code)
    if not safe:
        return {"accuracy_pct": 0.0, "avg_latency_ms": 999.0, "fitness": -999.0, "error": reason, "task_results": []}

    safe_builtins = {
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "abs": abs,
        "list": list,
        "dict": dict,
        "set": set,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    exec(compile(code, "<candidate>", "exec"), ns, ns)
    solve_fn = ns.get("solve")
    if not callable(solve_fn):
        return {"accuracy_pct": 0.0, "avg_latency_ms": 999.0, "fitness": -999.0, "error": "Missing solve()", "task_results": []}

    passed = 0
    latencies_ms: list[float] = []
    task_results: list[dict[str, Any]] = []

    for task in BENCHMARK_TASKS:
        t0 = time.perf_counter()
        try:
            # Repeat 40x to get stable sub-millisecond timing
            out = None
            for _ in range(40):
                out = solve_fn(task["id"], task["input"])
            dt_ms = ((time.perf_counter() - t0) * 1000.0) / 40.0
            ok = out == task["expected"]
        except Exception:
            dt_ms = 5.0
            ok = False

        if ok:
            passed += 1
        latencies_ms.append(dt_ms)
        task_results.append(
            {
                "Task": task["name"],
                "Status": "PASS" if ok else "FAIL",
                "Latency (ms)": round(dt_ms, 4),
            }
        )

    accuracy_pct = (passed / len(BENCHMARK_TASKS)) * 100.0
    avg_lat = float(np.mean(latencies_ms))
    fitness = round(accuracy_pct - 2.0 * avg_lat, 3)
    return {
        "accuracy_pct": round(accuracy_pct, 1),
        "avg_latency_ms": round(avg_lat, 4),
        "fitness": fitness,
        "error": None,
        "task_results": task_results,
    }


def evaluate_safely(code: str, timeout_s: float = 1.5) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_candidate_in_sandbox, code)
        try:
            return fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            return {"accuracy_pct": 0.0, "avg_latency_ms": 1500.0, "fitness": -999.0, "error": "TimeoutError", "task_results": []}


# ---------------------------------------------------------------------------
# 3. Evolutionary Mutator (3 Candidates per Generation)
# ---------------------------------------------------------------------------
def compose_strategy_code(applied_keys: list[str]) -> str:
    blocks = [
        "def solve(task_id, payload):",
    ]
    # Start from baseline blocks, replacing or adding mutated blocks
    if "two_sum_hashmap" in applied_keys:
        blocks.append(MUTATION_BLOCKS["two_sum_hashmap"][1])
    else:
        blocks.append(
            '''    if task_id == "two_sum_sorted":
        nums, target = payload["nums"], payload["target"]
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []'''
        )

    if "max_subarray_kadane" in applied_keys:
        blocks.append(MUTATION_BLOCKS["max_subarray_kadane"][1])
    else:
        blocks.append(
            '''    if task_id == "max_subarray":
        nums = payload["nums"]
        best = nums[0]
        for i in range(len(nums)):
            for j in range(i, len(nums)):
                s = sum(nums[i:j + 1])
                if s > best:
                    best = s
        return best'''
        )

    if "stack_parentheses" in applied_keys:
        blocks.append(MUTATION_BLOCKS["stack_parentheses"][1])
    else:
        blocks.append(
            '''    if task_id == "valid_parentheses":
        s = payload["s"]
        return s.count("(") == s.count(")") and s.count("[") == s.count("]")'''
        )

    for key in (
        "sliding_window_substr",
        "sort_merge_intervals",
        "binary_search_peak",
        "dp_coin_change",
        "freq_top_k",
        "dp_edit_distance",
        "monotonic_next_greater",
    ):
        if key in applied_keys:
            blocks.append(MUTATION_BLOCKS[key][1])

    blocks.append("    return None")
    return "\n".join(blocks) + "\n"


def step_evolution(state: dict[str, Any]) -> None:
    gen = state["generation"] + 1
    rng = np.random.default_rng(100 + gen)

    current_keys = list(state["applied_keys"])
    remaining = [k for k in MUTATION_BLOCKS if k not in current_keys]

    candidates = []
    for idx in range(3):
        if remaining and (idx < 2 or rng.random() < 0.8):
            chosen = str(rng.choice(remaining))
            cand_keys = current_keys + [chosen]
            desc = MUTATION_BLOCKS[chosen][0]
            cand_code = compose_strategy_code(cand_keys)
        else:
            # Include an occasional regression / unsafe AST mutation to prove the safety gate rejects it
            if idx == 2 and gen % 3 == 0:
                chosen = "unsafe_import_probe"
                cand_keys = current_keys
                desc = "Unsafe mutation probe (import os)"
                cand_code = "import os\ndef solve(t, p): return None\n"
            else:
                chosen = "noop_tweak"
                cand_keys = current_keys
                desc = "No-op parameter jitter"
                cand_code = state["champion_code"]

        res = evaluate_safely(cand_code)
        candidates.append(
            {
                "generation": gen,
                "candidate": f"G{gen}-C{idx + 1}",
                "mutation": desc,
                "keys": cand_keys,
                "code": cand_code,
                **res,
            }
        )

    # Strict promotion: only promote if strictly better fitness than champion
    best_cand = max(candidates, key=lambda c: c["fitness"])
    promoted = best_cand["fitness"] > state["champion_eval"]["fitness"]
    if promoted:
        state["applied_keys"] = best_cand["keys"]
        state["champion_code"] = best_cand["code"]
        state["champion_eval"] = best_cand

    state["generation"] = gen
    state["history"].append(
        {
            "generation": gen,
            "accuracy_pct": state["champion_eval"]["accuracy_pct"],
            "avg_latency_ms": state["champion_eval"]["avg_latency_ms"],
            "fitness": state["champion_eval"]["fitness"],
            "promoted_mutation": best_cand["mutation"] if promoted else "No promotion (kept champion)",
        }
    )
    state["last_candidates"] = candidates


def init_evolution_state() -> dict[str, Any]:
    base_eval = evaluate_safely(BASELINE_V1_CODE)
    return {
        "generation": 0,
        "applied_keys": [],
        "champion_code": BASELINE_V1_CODE,
        "champion_eval": base_eval,
        "history": [
            {
                "generation": 0,
                "accuracy_pct": base_eval["accuracy_pct"],
                "avg_latency_ms": base_eval["avg_latency_ms"],
                "fitness": base_eval["fitness"],
                "promoted_mutation": "Baseline v1",
            }
        ],
        "last_candidates": [],
    }


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
if "evo" not in st.session_state:
    st.session_state.evo = init_evolution_state()

evo = st.session_state.evo

with st.sidebar:
    st.header("🧬 Evolution Cockpit")
    max_gens = st.slider("Target Generations", min_value=1, max_value=10, value=10)

    if st.button("🚀 Run Full Evolution (to Target Gen)", type="primary", use_container_width=True):
        while st.session_state.evo["generation"] < max_gens:
            step_evolution(st.session_state.evo)
        st.rerun()

    if st.button("⏭️ Step +1 Generation", use_container_width=True):
        if st.session_state.evo["generation"] < 10:
            step_evolution(st.session_state.evo)
            st.rerun()

    if st.button("🔄 Reset to Baseline v1", use_container_width=True):
        st.session_state.evo = init_evolution_state()
        st.rerun()

st.title("🧬 Safe Recursive Self-Improving Agent & Strategy Optimizer")
st.caption("10-Task Algorithmic Benchmark · AST Safety Sandbox + Timeout · Strict Champion Promotion (Generations 1–10)")

champ = evo["champion_eval"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Current Generation", f"{evo['generation']} / 10")
k2.metric("Champion Accuracy %", f"{champ['accuracy_pct']:.1f}%")
k3.metric("Avg Latency", f"{champ['avg_latency_ms']:.4f} ms")
k4.metric("Champion Fitness", f"{champ['fitness']:.3f}")

hist_df = pd.DataFrame(evo["history"])
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(
    go.Scatter(
        x=hist_df["generation"],
        y=hist_df["accuracy_pct"],
        mode="lines+markers",
        name="Champion Accuracy %",
        line=dict(color="#10b981", width=3),
    ),
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(
        x=hist_df["generation"],
        y=hist_df["fitness"],
        mode="lines+markers",
        name="Fitness Score",
        line=dict(color="#6366f1", width=2.5, dash="dot"),
    ),
    secondary_y=True,
)
fig.update_layout(
    title="Recursive Self-Improvement Trajectory (Accuracy % & Fitness Score)",
    xaxis_title="Generation",
    template="plotly_dark",
    height=380,
    margin=dict(l=40, r=40, t=50, b=35),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.update_yaxes(title_text="Accuracy (%)", range=[0, 105], secondary_y=False)
fig.update_yaxes(title_text="Fitness Score", secondary_y=True)
st.plotly_chart(fig, use_container_width=True, key="evo_chart")

c_tasks, c_cands = st.columns(2)
with c_tasks:
    st.subheader("📋 10-Task Benchmark Scorecard (Current Champion)")
    st.dataframe(pd.DataFrame(champ["task_results"]), use_container_width=True, hide_index=True)

with c_cands:
    st.subheader("🧪 Latest Generation Candidate Mutations (3x)")
    if evo["last_candidates"]:
        cand_df = pd.DataFrame(
            [
                {
                    "Candidate": c["candidate"],
                    "Mutation": c["mutation"],
                    "Accuracy %": c["accuracy_pct"],
                    "Fitness": c["fitness"],
                    "Sandbox": c["error"] or "PASS",
                }
                for c in evo["last_candidates"]
            ]
        )
        st.dataframe(cand_df, use_container_width=True, hide_index=True)
    else:
        st.info("Click **Run Full Evolution** or **Step +1 Generation** to evaluate 3 mutated candidates.")

st.divider()
st.subheader("🔀 Strategy Diff Viewer: Generation 1 (Baseline v1) vs. Current Champion")
d1, d2 = st.columns(2)
with d1:
    st.markdown("**Generation 0/1 — Naive Baseline (`v1`)**")
    st.code(BASELINE_V1_CODE, language="python")
with d2:
    st.markdown(f"**Generation {evo['generation']} — Self-Improved Champion**")
    st.code(evo["champion_code"], language="python")

diff_text = "".join(
    difflib.unified_diff(
        BASELINE_V1_CODE.splitlines(keepends=True),
        evo["champion_code"].splitlines(keepends=True),
        fromfile="baseline_v1.py",
        tofile=f"champion_gen_{evo['generation']}.py",
    )
)
if diff_text:
    with st.expander("View Unified Code Diff"):
        st.code(diff_text, language="diff")
