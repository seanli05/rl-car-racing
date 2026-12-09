import torch
from torch import nn

IMG_WIDTH = 96
IMG_HEIGHT = 96
K = 2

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
            nn.Linear(12*12*64, 1024),
            nn.ReLU(),
            nn.Linear(1024, 128),
            nn.ReLU(),
            # only difference in this variant is output head
            # 6 nodes, representing 3 parameters * 2 gaussian curves
            nn.Linear(128, K*3)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.linear_head(x)
        return x

    def loss(self, images, labels):
        params = self.forward(images)

        weights = params[:,:K]
        mu = params[:, K:2*K]
        log_sigma = params[:,2*K:]


        # softmax mixture weights into probs
        mix = torch.distributions.Categorical(logits=weights)
        sigma = torch.exp(log_sigma).clamp(min=0.01)
        comp = torch.distributions.Normal(loc=mu, scale=sigma)

        mog = torch.distributions.MixtureSameFamily(mix, comp)

        nll = -mog.log_prob(labels.squeeze(-1))

        return nll.mean()

    def predict(self, images):
        params = self.forward(images)
        
        weights = params[:,:K]
        mu = params[:, K:2*K]

        idx = weights.argmax(dim=1, keepdim=True)   # (B, 1): best component for each frame
        return mu.gather(1, idx)                    # (B, 1): that component's mu, per frame