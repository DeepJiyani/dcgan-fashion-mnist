# Deep Convolutional GAN (DCGAN) for Fashion-MNIST

A deep convolutional GAN built with TensorFlow/Keras that learns to **generate new clothing images** (28×28 grayscale) from random noise, trained on the 60,000-image Fashion-MNIST dataset.

## How it works

- **Generator** (about 2.3M parameters): 100-dimensional random noise → Dense → reshape to 7×7×256 → strided transposed convolutions (7×7 → 14×14 → 28×28) with batch normalisation and LeakyReLU → tanh output image.
- **Discriminator** (about 0.2M parameters): two strided convolutions (28×28 → 14×14 → 7×7) with LeakyReLU and dropout → one real/fake score (logit).
- **Custom adversarial training loop** (a subclassed `keras.Model` with its own `train_step` and `tf.GradientTape`): the discriminator and generator are updated alternately each batch.
- **Training stabilisation**: the DCGAN guidelines (Radford et al., 2015): batch normalisation, strided convolutions instead of pooling, Adam with learning rate 0.0002 and beta_1 = 0.5 for both networks, plus one-sided label smoothing (real targets 0.9).
- **Monitoring**: a Keras callback saves a 4×4 grid from the same fixed noise after every epoch, so you can watch the generator improve.

### Why DCGAN

An earlier version of this notebook used upsampling layers without batch normalisation and gave the discriminator a 10× smaller learning rate than the generator. After 5 epochs it suffered **mode collapse**: the generator produced one near-identical black-and-white shape for every input. Rebuilding it with the standard DCGAN design fixed this.

## Project structure

```
gan-fashion-mnist/
├── notebooks/gan_fashion_mnist.ipynb   # data pipeline, both networks, training loop, image generation
├── outputs/generated_images/          # 4x4 sample grid saved after each epoch
├── outputs/models/                    # saved generator weights
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/gan_fashion_mnist.ipynb
```

Fashion-MNIST downloads automatically on the first run. Training runs for 20 epochs by default (the `EPOCHS` variable): about 75 minutes on a laptop CPU, or a few minutes on a GPU (the notebook also runs in Google Colab).
