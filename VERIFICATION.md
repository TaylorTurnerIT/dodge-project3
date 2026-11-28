# Verification record

## Repository preparation

The repository was initialized locally from `dodge-native` git archive commit `c39962051178b9dd140b0ee9d92bc55b768eb24c`. The HNN source was copied from `/Users/taylor/.t3/projects/hnn-road-game/hnn` at Taylor's specified location. Training and evaluation were not run.

`hnn/features.py` was not present in the specified source directory and Taylor explicitly accepted its omission. `train.py` does not import it. The inventory file `project3-file-inventory.md` was not available, as Taylor reported.

## Data hashes

- `hnn/data/physics_train.ndjson`: `f03bd41c12b95e4da3f9280d53bb21125e7c4b00b210854e0dccc893914b84a0`
- `hnn/data/physics_val.ndjson`: `cbd40e5e886284e00f529e8b6637003671bc3d4fde8f6cf6e0f88731e52c4880`
- `hnn/physics.pt`: `50f971f43cbf77317b72d45894ed9e2dcbaf02ab00264cf6a4f4bd93d7d1cd7b`

## State and limits

The clean-clone reproduction, Rust build and tests, Python training, weight export, fidelity evaluation, arrival evaluation, and gameplay were not run. No results are asserted. Git LFS was initialized and both NDJSON files were committed as LFS pointers. The required per-command invocation is `nix shell nixpkgs#git-lfs -c git lfs ...`.

Do not publish this repository until the owner completes LFS setup and verification. Foundation model choice and comparison remain TBD. HPC execution remains with Taylor.

## Review and publication gates

The README originally trained the potential controller and passed its output to the physics exporter. Those are different model formats. The instructions now train the physics model and export its checkpoint. The event model used for fidelity has additional components, so equivalence to the exported physics model remains unverified. The generated pixel data is not consumed by physics training.

The fidelity command now iterates over the requested nonconsecutive seeds. The `validate_field` example uses its own hard-coded seeds, whose protected-seed status has not been checked. Do not run it until that check passes. The Python dependency pins have not been installed or tested.

The initial tracked-tree publication scan found 0 private identifier matches, 2 protected-seed fixed-string matches in `assets/dodge.p8`, and 1 email-pattern match in `hnn/physics.pt`. Both protected-seed matches are substrings of longer digit sequences. The email-pattern match occurs in a binary checkpoint. The standing rule blocks a push for any match; no exception has been applied.

The one-minute system load was above 8 during this review. Build, training, evaluation, and clean-room verification remain blocked by the load gate. The private GitHub repository exists but has not been pushed.
