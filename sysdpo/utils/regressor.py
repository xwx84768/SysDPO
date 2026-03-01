# ResNet-50 image attribute regressor.
#
# The Regressor class and pretrained checkpoint are from:
#   Latent2im: Latent Space Consistency Loss for Text-to-Image Generative Model
#   Zhuang et al., ICLR 2021. https://github.com/KelestZ/Latent2im
#
# Checkpoint download:
#   https://drive.google.com/file/d/1sGkNf1oDgTOOn98YflUKGmKvqDeyLNb4/view?usp=drive_link

import torch
import torch.optim as optim
from torchvision import transforms
from PIL import Image
import os

class Regressor(torch.nn.Module):
    def __init__(self, regressor_path=None):
        """
        ResNet-50 image attribute regressor from Latent2im (Zhuang et al., ICLR 2021).

        Args:
            regressor_path: Path to the regressor checkpoint. If None, reads
                from the REGRESSOR_PATH environment variable.
        """
        if regressor_path is None:
            regressor_path = os.getenv('REGRESSOR_PATH', None)
            if regressor_path is None:
                raise ValueError("regressor_path must be provided or set via REGRESSOR_PATH environment variable")
        super(Regressor, self).__init__()
        self.resnet = torch.hub.load('pytorch/vision:v0.5.0', 'resnet50', pretrained=True)
        self.resnet.fc = torch.nn.Linear(2048, 40)
        ckpt = torch.load(regressor_path)
        self.resnet.load_state_dict(ckpt['model'])
        self.preprocess = transforms.Compose([
				        transforms.Resize(256),
				        transforms.CenterCrop(256),
				        transforms.ToTensor(),
				        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
				    ])
        self.attributes = ["dirty",
                            "daylight",
                            "night",
                            "sunrisesunset",
                            "dawndusk",
                            "sunny",
                            "clouds",
                            "fog",
                            "storm",
                            "snow",
                            "warm",
                            "cold",
                            "busy",
                            "beautiful",
                            "flowers",
                            "spring",
                            "summer",
                            "autumn",
                            "winter",
                            "glowing",
                            "colorful",
                            "dull",
                            "rugged",
                            "midday",
                            "dark",
                            "bright",
                            "dry",
                            "moist",
                            "windy",
                            "rain",
                            "ice",
                            "cluttered",
                            "soothing",
                            "stressful",
                            "exciting",
                            "sentimental",
                            "mysterious",
                            "boring",
                            "gloomy",
                            "lush"]
        self.attributes = {self.attributes[i]: i for i in range(len(self.attributes))}

    def forward(self, images, attribute=None):
        if isinstance(images[0], str):
            images = [Image.open(image) for image in images]  # .convert('RGB')
        input_batch = [self.preprocess(image) for image in images]
        input_batch = torch.stack(input_batch)
        # input_batch = input_tensor.unsqueeze(0)  # mini-batch
        device = self.resnet.fc.weight.device
        input_batch = input_batch.to(device)

        with torch.no_grad():
            outputs = self.resnet(input_batch)

        if attribute:
            outputs = [output[self.attributes[attribute]] for output in outputs]
        return outputs