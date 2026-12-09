"""The small conv networks of the visual backbone screen (scripts/visual/backbone_screen.py), shared with training so a
backbone trained there loads here: a 4-layer stride-2 conv trunk (window_probe.py's probe) with a 256-d dense layer, the pose
regressor on it (supervised bound) and a conv autoencoder whose 256-d code is a frozen backbone without pose labels."""
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp


class Trunk(nn.Module):
    """4 stride-2 3x3 convs (32, 64, 64, 128) and a 256-d dense layer; uint8 images in."""
    relu_out: bool = True

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        for f in (32, 64, 64, 128):
            x = nn.relu(nn.Conv(f, (3, 3), strides=(2, 2))(x))
        x = nn.Dense(256)(x.reshape((x.shape[0], -1)))
        return nn.relu(x) if self.relu_out else x


class PoseCNN(nn.Module):
    @nn.compact
    def __call__(self, x, features=False):
        h = Trunk()(x)
        return h if features else nn.Dense(4)(h)


class AutoEncoder(nn.Module):
    shape: tuple   # (H, W)

    @nn.compact
    def __call__(self, x, features=False):
        z = Trunk(relu_out=False, name="encoder")(x)
        if features:
            return z
        H, W = self.shape
        h16, w16 = -(-H // 16), -(-W // 16)
        y = nn.relu(nn.Dense(h16 * w16 * 128)(z)).reshape((-1, h16, w16, 128))
        for f in (64, 64, 32):
            y = nn.relu(nn.ConvTranspose(f, (3, 3), strides=(2, 2))(y))
        y = nn.sigmoid(nn.ConvTranspose(3, (3, 3), strides=(2, 2))(y))
        return y[:, :H, :W]


def load_encoder(path, kind, window):
    """A saved network (flax msgpack from backbone_screen.py) as a frozen image -> 256-d feature function. kind: ae (the
    autoencoder's code) or sup (the pose CNN's penultimate layer); window (W, H)."""
    W, H = window
    model = AutoEncoder(shape=(H, W)) if kind == "ae" else PoseCNN()
    target = model.init(jax.random.PRNGKey(0), jnp.zeros((1, H, W, 3), jnp.uint8))
    with open(path, "rb") as f:
        params = flax.serialization.from_bytes(target, f.read())
    return lambda images: model.apply(params, images, features=True)
