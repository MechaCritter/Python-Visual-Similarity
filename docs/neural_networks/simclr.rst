SimCLREmbedder
==============

Use a SimCLRv1 ResNet-50 to compare images by the features produced after
global average pooling. The embedder discards the classifier and contrastive
projection head. The 1x, 2x and 4x encoders produce 2048, 4096 and 8192
features per image, respectively.

Install ``pyvisim[nn]``. Choose a
`SimCLRv1 checkpoint <https://github.com/google-research/simclr#pre-trained-models-for-simclrv1>`_
and follow the `PyTorch converter instructions <https://github.com/tonylins/simclr-converter>`_.
Pass the resulting local file and matching variant to the embedder.
The example uses the 1x model.

.. code-block:: python

   from pyvisim.neural_networks import SimCLREmbedder

   encoder = SimCLREmbedder("resnet50-1x.pth", variant="resnet50-1x")
   features = encoder.embed(["first.jpg", "second.jpg"])
   encoder.save_to_disk("images.safetensors")
   restored = SimCLREmbedder.load_from_disk("images.safetensors")

The encoder resizes the shorter image side to 256 pixels and takes a
256-pixel square center crop. RGB channels are scaled to [0, 1].
By default, the output vectors have unit L2 norm. Set ``normalize=False``
for the raw pooled features. Saved files include the trained backbone,
so loading a saved embedder needs no network access or original checkpoint.

.. autoclass:: pyvisim.neural_networks.SimCLREmbedder
   :members:
