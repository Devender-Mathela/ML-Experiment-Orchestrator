# Project Coding Prompt & Rules

**Always read and follow these rules before executing any task or writing any code in this repository.**

## Core Coding Principles

1. **Simple, Clean, and Beginner-Friendly**
   - Write straightforward, readable code with zero unnecessary complexity.
   - Avoid over-engineering, premature abstractions, deep inheritance trees, or overly clever constructs.
   - Use clear names, small single-purpose functions, shallow nesting, and early returns.
   - Add brief, plain-English docstrings and comments that explain *why* (not obvious *what*).

2. **Minimum Code, Maximum Output**
   - Write the minimum amount of code required to cleanly deliver the full feature.
   - Lean directly on our trusted open-source toolbox (`FastAPI`, `pandas`, `Pandera`, `ydata-profiling`, `rapidfuzz`, `Plotly`, `scikit-learn`, `feature-engine`, `imbalanced-learn`, etc.) instead of writing custom boilerplate.

3. **Never Compromise Core Functionality**
   - Keep the code minimal and clean, **but never cut, weaken, or alter required functionality** just to make files shorter.
   - You may write more lines whenever needed so that every requirement, edge case, and architectural guarantee (e.g., zero data leakage, human-in-the-loop checkpoints, schema validation) works 100% faithfully.

4. **Pre-Implementation Checklist**
   - Confirm how each function maps directly to the agreed architecture/plan.
   - Keep modules small, focused, and easy for a beginner to read from top to bottom.
   - Verify functionality with clear, minimal tests after changes.
