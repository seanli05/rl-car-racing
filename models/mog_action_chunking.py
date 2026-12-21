import torch
from torch import nn

IMG_WIDTH = 96
IMG_HEIGHT = 96
FRAMES_CHUNKED = 60
K = 2  # mixture components
MIN_SIGMA = 0.01  # floor on each component's std: stops variance collapse (NLL -> -inf)

class NN(nn.Module):
    HORIZON = FRAMES_CHUNKED
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # in: 96x96x3
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            # 96x96x16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 48x48x16

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            # 48x48x32
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            #24x24x32

            nn.Conv2d(in_channels=32, out_channels=64, stride=2, kernel_size=3, padding=1),
            # 12x12x64
            nn.ReLU()
        )

        self.linear_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12*12*64, 2048),
            nn.ReLU(),
            nn.Linear(2048, 512),
            nn.ReLU(),
            # K mean trajectories + K std trajectories (FRAMES_CHUNKED steps each) + K mixture logits:
            # 2*60 + 2*60 + 2 = 242 outputs
            nn.Linear(512, 2*K*FRAMES_CHUNKED + K)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.linear_head(x)
        return x

    def _split(self, params):
        """(B, 2*K*H + K) raw outputs -> (logits (B, K), mu (B, K, H), sigma (B, K, H)), H = FRAMES_CHUNKED.

        Layout: the K mean trajectories (component 0's H steps, then component 1's, ...), then the
        K log-std trajectories in the same order, then the K mixture logits. The one place the layout
        and the sigma floor are defined, so loss, predict and mixture always read them the same way.
        """
        B, H = params.shape[0], FRAMES_CHUNKED
        mu = params[:, :K*H].reshape(B, K, H)
        log_sigma = params[:, K*H:2*K*H].reshape(B, K, H)
        weights = params[:, 2*K*H:]
        sigma = torch.exp(log_sigma).clamp(min=MIN_SIGMA)
        return weights, mu, sigma

    def loss(self, images, labels):
        params = self.forward(images)
        weights, mu, sigma = self._split(params)

        # softmax mixture weights into probs
        mix = torch.distributions.Categorical(logits=weights)

        # batch_shape: (Bx2)
        # event_shape: (60)
        comp = torch.distributions.Independent(torch.distributions.Normal(loc=mu, scale=sigma), 1)

        mog = torch.distributions.MixtureSameFamily(mix, comp)

        nll = -mog.log_prob(labels.squeeze(-1))

        return nll.mean()

    def predict(self, images):
        weights, mu, _ = self._split(self.forward(images))

        idx = weights.argmax(dim=1)                 # (B,): the highest-weight component of each frame
        return mu[torch.arange(len(idx)), idx]      # (B, H): that component's mean trajectory, per frame

    def mixture(self, images):
        """(pi (B, K), mu (B, K, H), sigma (B, K, H)): the predicted distribution over steering chunks.
        pi are the softmaxed mixture weights; mu and sigma each component's per-step mean and std."""
        weights, mu, sigma = self._split(self.forward(images))
        return torch.softmax(weights, dim=1), mu, sigma