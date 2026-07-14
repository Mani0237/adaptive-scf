# Third-party data

## SCFbench

The optional external benchmark geometries under
`data/external/scfbench/` come from
[ByteDance Seed SCFbench](https://huggingface.co/datasets/ByteDance-Seed/SCFbench),
a derivative of ChEMBL.

- Dataset license: CC BY-SA 3.0
- Authors: Zhe Liu, Yuyan Ni, Zhichen Pu, Qiming Sun, Siyuan Liu, and Wen Yan
- Paper: *Towards a Transferable Acceleration Method for Density Functional
  Theory*, arXiv:2509.25724
- Files used here: the OOD `base/data.lmdb` geometry and metadata component,
  plus the upstream license and README

No SCFbench density matrices, Fock matrices, or learned model weights are
required by this project. The importer records the source index and license in
every generated molecule record.

The upstream LMDB stores pickled Python values. Load only the official file or
another source you trust.
