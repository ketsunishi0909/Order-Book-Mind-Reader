"""Opening the model.

probes    what can be read out of the activations (linear probes, with a
          random-network control)
sae       a sparse autoencoder that splits activations into features, and
          labels each feature by the book quantity it tracks
patching  which directions the model actually uses: activation patching and
          directional ablation
"""
