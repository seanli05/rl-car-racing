import torch
from torch import nn

IMG_WIDTH = 96
IMG_HEIGHT = 96
FRAMES_CHUNKED = 60
MIN_SIGMA = 0.01  # floor on each component's std: stops variance collapse (NLL -> -inf)

class NN(nn.Module):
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
            # only difference in this variant is output head
            # 6 nodes, representing 3 parameters * 2 gaussian curves
            nn.Linear(512, 2 + 2*2*60)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.linear_head(x)
        return x

    def _split(self, params):
        """(B, 3K) raw outputs -> (logits, mu, sigma), each (B, K). The one place the output layout
        and the sigma floor are defined, so loss, predict and mixture always read them the same way."""
        weights = params[:, :K]
        mu = params[:, K:2*K]
        log_sigma = params[:, 2*K:]
        sigma = torch.exp(log_sigma).clamp(min=MIN_SIGMA)
        return weights, mu, sigma

    def loss(self, images, labels):
        params = self.forward(images)
        weights, mu, sigma = self._split(params)

        # softmax mixture weights into probs
        mix = torch.distributions.Categorical(logits=weights)
        comp = torch.distributions.Normal(loc=mu, scale=sigma)

        mog = torch.distributions.MixtureSameFamily(mix, comp)

        nll = -mog.log_prob(labels.squeeze(-1))

        return nll.mean()

    def predict(self, images):
        weights, mu, _ = self._split(self.forward(images))

        idx = weights.argmax(dim=1, keepdim=True)   # (B, 1): best component for each frame
        return mu.gather(1, idx)                    # (B, 1): that component's mu, per frame

    def mixture(self, images):
        """(pi, mu, sigma), each (B, K): the predicted steering distribution, for display
        (model_testing/watch.py --dist). pi are the softmaxed mixture weights."""
        weights, mu, sigma = self._split(self.forward(images))
        return torch.softmax(weights, dim=1), mu, sigma