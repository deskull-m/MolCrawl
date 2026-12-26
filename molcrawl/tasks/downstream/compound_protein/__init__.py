"""Compound-protein multimodal downstream task (skeleton).

This package is the landing spot for the flagship multimodal downstream
task described in
``docs/09-future_models/COMPOUND_PROTEIN_MULTIMODAL_PROCESS.ja.md``. It
will host:

- a dual encoder that aligns :class:`molcrawl.models.chemberta2` and
  :class:`molcrawl.models.esm2` embeddings on compound / protein pairs
  sourced from ChEMBL, BindingDB, PDBbind, ...
- a conditional generator that uses protein embeddings to condition the
  :class:`molcrawl.models.gpt2` compound decoder on target context
- a shared evaluation harness for binding prediction, target retrieval,
  binding affinity, novelty, and cross-family generalization

The design note above tracks scope and open questions. This package
does not yet provide training, generation or evaluation entry points.
"""
