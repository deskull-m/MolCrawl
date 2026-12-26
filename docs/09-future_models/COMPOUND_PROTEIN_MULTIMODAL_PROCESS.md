# Compound–protein integration proposal

[日本語](COMPOUND_PROTEIN_MULTIMODAL_PROCESS.ja.md)

## Scope

The [downstream package](../../molcrawl/tasks/downstream/compound_protein/__init__.py)
is a placeholder. This note records its proposed scope. It does not describe
a released model, an approved dataset or measured results.

[ChEBI-20](../../molcrawl/tasks/evaluation/chebi20/evaluator.py) evaluates
SMILES and descriptions in both directions. [ProteinGym](../../molcrawl/tasks/evaluation/proteingym/)
scores variant effects. Neither establishes binding to a specified target.

## Proposed stages and evidence needed

1. **Pairs.** Candidate sources include ChEMBL, BindingDB and PDBbind.
   Record releases, permitted uses, identifiers, assay units and duplicate handling.
   Document how missing measurements differ from measured negatives.
2. **Alignment.** Compare a ChemBERTa-2 compound encoder and an ESM-2 protein
   encoder on paired inputs. Report target retrieval, binding classification
   and affinity regression separately against single-input baselines.
3. **Conditional generation.** Condition a GPT-2 compound decoder on protein
   representations. Compare against an unconditional decoder and shuffled targets.
   Report validity and novelty separately from evidence for target specificity.

## Open decisions

Before reporting results, publish the split definitions, checks for shared
scaffolds and protein families, metric definitions and checkpoint identities.
The pairing objective, conditioning interface and acceptance criteria remain
open. No joint training protocol for all five modalities is specified.
