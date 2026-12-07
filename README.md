# Language Model Construction in SpherePOP

## Computation, Learning, and Checked Execution

**Flyxion**

This project develops a language model from first principles while making the structure of its computation explicit. It combines a textbook with executable Python implementations of dependency graphs, event histories, differentiation, transformer layers, attention caches, expert routing, and training experiments.

The central question is how to describe a trainable model so that its construction can be inspected separately from its numerical execution. SpherePOP provides a vocabulary for commitment, dependency, refusal, and observation. PyTorch supplies tensor arithmetic, automatic differentiation, and optimization.

[Read the textbook](https://standardgalactic.github.io/spherepop-llm/language-model-construction.pdf) or explore the [LaTeX source](language-model-construction.tex).

## The Main Idea

A language model is a composition of operations whose outputs depend on earlier values and learned parameters. Training propagates derivatives through those dependencies. Generation repeatedly extends a sequence, while caching retains computations whose dependencies have not changed.

The textbook makes these relationships explicit through programs composed of named nodes. Each node declares an operator, ordered operands, and attributes. Its construction is recorded as an event history built from four operations. Bind records a dependency without identifying the related objects. Pop commits an available option. Refuse records an inadmissibility together with a reason. Collapse observes a history under a named rule.

An application profile connects these operations to numerical programs. Operand slots are represented by tagged bindings, causal masks by documented refusals, and observations of individual nodes by certified rules named for those nodes. A dataflow verifier checks that the recorded construction corresponds to the declared program.

The program declaration, the event history, the external inputs, and the operator implementations together determine numerical execution. Their roles remain distinct: the history describes construction, the verifier checks structural requirements, and the executor produces tensor values.

## What the Textbook Develops

The text begins with worlds, event transitions, replay, and the boundary between the core calculus and the conventions of the application profile. It then develops a scalar reverse-mode differentiation engine, showing why local derivative rules and accumulation across shared dependencies are needed in addition to a recorded execution order.

A minimal next-token model introduces embeddings, vocabulary logits, and cross-entropy. The model is expressed both directly in PyTorch and through the program layer, so that outputs, gradients, and parameter updates can be compared. The transformer chapters assemble causal attention, rotary positional encoding, root-mean-square normalization, feed-forward layers, and residual connections. A synthetic character corpus whose entropy is computed exactly provides a controlled setting for training and for examining grammatical dependencies.

The inference chapters investigate key-value caching, the conditions under which retained values remain valid, and the memory costs of different attention architectures. Multi-query and grouped-query attention reduce storage through sharing. Latent attention stores a compressed representation, and algebraic absorption allows attention to operate on that representation without reconstructing the full historical keys and values.

Later chapters examine mixture-of-experts routing, selection-bias load balancing, multi-token prediction, and teacher-student distillation. The closing discussion distinguishes structural validation, numerical agreement, reproducibility, and evidence about learned behavior.

## Scope of the Program-Level Check

The declared-program form covers the baseline transformer, including its multi-query and grouped-query variants. Latent attention, mixture-of-experts layers, and multi-token prediction are implemented as direct PyTorch modules and are examined by closed-form cost formulas and small experiments. They do not have program nodes, so the program-level checks do not reach them.

## Implementation

`kernel.py` defines the event-history machinery, including atomic proposals and the canonical history envelope. `program.py` defines computational declarations, the dataflow verifier, and the executor, and `scalar.py` supplies the elementary differentiation example.

`models.py` contains the minimal model and the baseline transformer in direct and declared-program forms. `attn.py` contains the attention variants, expert layers, auxiliary prediction components, and language-model modules used in the architectural experiments.

`session.py` handles bounded decoding sessions and retained observations. `ledger.py` records relationships between training steps and checkpoint consistency. `data.py` defines the synthetic corpus and character encoding, `train.py` supplies training and evaluation utilities, and `probe.py` computes the exact source statistics, the window-protocol oracle, and the agreement probe.

The `exp_*.py` files are experiment drivers. `results_attn.json` and `results_more.json` hold the per-seed results for the attention comparison and the additional training experiments.

The declared-program baseline and the direct PyTorch architectural experiments serve complementary purposes. The former examines the correspondence between construction and execution. The latter provides a compact setting for exploring learning and memory trade-offs.

## Running the Experiments

The code uses Python and PyTorch, with NumPy for the ledger. The reported results were produced with Python 3.13 and PyTorch 2.15 on the CPU backend, using two cores. Create an environment from the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy
```

Begin with the comparison between the direct and declared-program models, which also runs the tampered-history, generation, and fixture checks:

```bash
python exp_equiv.py
```

The scalar differentiation, causal negative control, and rotary checks can be run independently:

```bash
python exp_scalar.py
python exp_control.py
python exp_rope.py
```

The cache, decoding-session, and ledger experiments examine retained state and consistency:

```bash
python exp_cache.py
python exp_session.py
python exp_ledger.py
```

The longer training comparisons are:

```bash
python exp_train.py
python exp_more.py
```

These scripts write their results to `results_attn.json` and `results_more.json` in the working directory and overwrite the supplied files. Copy the supplied files first if you want to compare recorded and newly generated results. Training uses fixed seeds, but small numerical differences across machines and library versions are expected, so compare results within the per-seed spread and not bit for bit.

For a controlled CPU thread budget, set:

```bash
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
```

## Interpreting the Results

Each experiment addresses a particular question. Agreement between the program executor and a direct implementation checks whether the construction preserves the computation on the tested inputs. An independently written module with parameters mapped from the program supplies a second comparison. Tampered histories test whether the verifier can fail. Scalar derivative comparisons check the implemented derivative rules and accumulation. Cached and uncached decoding comparisons examine reuse under a fixed prefix and model configuration. Cache measurements check storage accounting, and validation losses describe learning on the specified corpus, measured against an oracle that uses the exact source distribution.

These forms of evidence are related but do not replace one another. A structurally valid history does not establish numerical correctness, and numerical agreement does not establish language understanding. The models are deliberately small, and the experiments are intended to expose mechanisms and trade-offs, not to establish performance at industrial scale.

## Building the Textbook

The source uses `fontspec` with TeX Gyre Pagella and TeX Gyre Cursor, and the bibliography is inside the `.tex` file. Compile with XeLaTeX, running it twice to resolve references. With `latexmk` installed:

```bash
latexmk -xelatex -interaction=nonstopmode language-model-construction.tex
```

## SpherePOP Background

The broader [SpherePOP project](https://github.com/standardgalactic/spherepop) develops the event-history framework, its normative specification, and related implementations. The textbook pins the specification to commit `ea0821a9a1418ecf29b5ce1659c94385a1ac7d69`.

This project applies that framework to numerical computation and language-model construction. Its application conventions are distinguished from the core semantics, and the textbook treats the separate circle-calculus reduction language as related work, not as the tensor execution backend.
