# Local submodule diagnostics

## COLMAP initial relative pose logging

`colmap-debug-initial-relative-pose.patch` adds diagnostic logging to
COLMAP's `IncrementalMapper::RegisterInitialImagePair`.

It prints the initial relative rotation and translation when an initial
image pair is registered.

This is a debugging aid only. It does not change the reconstruction
algorithm or mapper configuration.

The patch documents a local diagnostic modification used during
development. It is not required for normal execution.

## HLoc

No reproducible HLoc patch is currently included in this directory.
