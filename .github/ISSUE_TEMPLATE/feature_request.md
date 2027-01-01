---
name: Feature request
about: Propose a new capability or an extension to HyPhi
title: ""
labels: enhancement
assignees: ""
---

## Summary

A clear, one or two sentence description of the proposed capability.

## Motivation

What need this serves. For a new method (a curvature, an entropy estimator, a connectivity measure, a
modality), name the reference that defines it.

## Area

Delete the ones that do not apply:

- Curvature and flow core
- Entropy estimators
- Public API, docs, and reproducibility
- Modalities and connectivity adapters (EEG, MEG, fNIRS, fMRI, HyPyP interop)
- Statistics and null models
- Benchmarks and simulations
- Visualization and embeddings
- CI, packaging, pipeline

## Proposed scope

What the change adds, in which module under `code/hyphi/`, and how it connects to the pipeline (a
modality, for example, gives a connectivity matrix for `analyses.build_sliding_window_graphs`). Use
HyPyP, MNE and NetworkX for what they already offer.

## Done when

For example a test, a tutorial, or the new functions in the public API.
