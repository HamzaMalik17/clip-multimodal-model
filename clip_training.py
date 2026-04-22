# %% [markdown]
# <hr>
# 
# **<h1><b> CS437/CS5317/EE414/EE513 Deep Learning | <span style="color: #FFC72C;"> PA4</span></b></h1>**
# 
# <hr>
# 
# # <span style="color: #FFC72C;">**Submission Guidelines**</span>
# 
# - <span style="color: #DA291C;">Please rename the file to `<RollNumber>_PA4_1`.</span>
# - <span style="color: #DA291C;">Please also submit a **.py** file of every Notebook. You can do this by exporting your **ipynb** to a Python script.</span>
# - <span style="color: #DA291C;">Please submit a zipped folder of both your Jupyter Notebooks and Python script files.</span>

# %% [markdown]
# ### Name: Hamza Malik
# ### Roll Number: 26100060

# %% [markdown]
# ![Alt Text](mon.jpg)

# %% [markdown]
# <h1 style="font-family: 'Impact', sans-serif; color: red; text-transform: uppercase; letter-spacing: 2px; text-align: center;">
#     Money Heist: The AI Hostage Crisis (100 Marks) 🎭
# </h1>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# The vault is sealed. The alarms are blaring. Outside, the police have surrounded the Royal Mint, waiting for the perfect moment to storm in. But inside, something much bigger is at play.
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# At the heart of the operation lies a <b>money-making machine</b>—a masterpiece of engineering, capable of printing billions. But there’s a catch: it will only operate if a <b>Deep Learning Model achieves over 90% accuracy on a given dataset</b>.
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# The gang has left nothing to chance. A randomizer determines which model must be implemented from scratch. Berlin hovers over the button. He smirks, then presses it. The screen flashes. The room holds its breath.
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 48px; font-weight: bold; text-align: center; color: #FF0000; text-shadow: 3px 3px 5px black;">
#     C L I P
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# The Professor’s plan depends on it. The machine won’t work without it. Without the machine, the heist fails. And if the heist fails... so do you.
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# You are not just another hostage. <b>You are the only one who knows how to build this model.</b>
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# The masked figures—Berlin, Tokyo, and the rest of the gang—watch you closely. Their voices cut through the tension:
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px;">
# 🦹‍♂️ <b>Berlin</b>: <i>"You have one shot. No retries. No second chances."</i>  
# 💀 <b>Tokyo</b>: <i>"If you fail, the plan collapses… and so do you."</i>  
# 🧠 <b>Professor</b> (through an earpiece): <i>"This is what you were born for. Write the model. Save yourself."</i>
# </p>
# 
# <h2 style="font-family: 'Impact', sans-serif; color: black; text-transform: uppercase; text-align: center;">
# 🎯 Your Mission
# </h2>
# 
# <ul style="font-family: 'Arial', sans-serif; font-size: 16px;">
# <li>✅ Implement the <b>custom CLIP model</b> to classify the images based on their descriptions.</li>
# <li>✅ Achieve <b>at least 90% accuracy</b>—or the machine stops printing.</li>
# <li>✅ <b>One shot. One model. One chance to escape.</b></li>
# </ul>
# 
# <h2 style="font-family: 'Impact', sans-serif; color: silver; text-transform: uppercase; text-align: center;">
# 🔥 <b>Are you ready to outsmart the system and break free?</b> The heist begins <b>now.</b>
# </h2>

# %% [markdown]
# CLIP, developed by OpenAI, is designed to understand and connect textual descriptions with corresponding images. Unlike traditional models that operate within a single modality, CLIP learns to map both text and images into a shared feature space. This shared space enables the model to grasp the relationship between visual content and textual descriptions, making it possible to perform tasks that involve both types of information. For example, CLIP can interpret a sentence and find the image that best matches this description or generate a textual description for a given image.
# 
# The ability to learn representations across different modalities opens up new possibilities for tasks that CLIP wasn't explicitly trained for. One of the most intriguing applications is zero-shot classification, where CLIP can classify images into categories it has never seen during training, simply based on the similarity of the image to textual descriptions of those categories. Another powerful feature is the ability to find the closest image match to a query caption, which can be particularly useful for image retrieval and recommendation systems.
# 
# By implementing CLIP, we move beyond single-modality tasks and explore the potential of models that understand and integrate multiple forms of information. This approach not only enhances the capabilities of our models but also expands the range of applications they can address, making them more versatile and powerful in handling complex real-world tasks.
# 
# Here is a list of resources to help you with this part:
# - [CLIP — Intuitively and Exhaustively Explained](https://medium.com/towards-data-science/clip-intuitively-and-exhaustively-explained-1d02c07dbf40) - A good article to get an overview of CLIP.
# - [The Annotated CLIP](https://amaarora.github.io/posts/2023-03-06_Understanding_CLIP.html) - A two-part series on a more implementation-focused overview of CLIP.
# - [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) - The official CLIP paper

# %% [markdown]
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# The system has locked in a <b>default set of libraries</b>—the only tools at your disposal. No exceptions. No upgrades. No external imports.  
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 16px; text-align: justify;">
# Tampering with this restriction will trigger an <b>irreversible failure</b>. The system will collapse. The machine will shut down. The heist will fall apart. And so will you.
# </p>
# 
# <p style="font-family: 'Arial', sans-serif; font-size: 26px; text-align: center; font-weight: bold; color: red;">
# ⚠️ One wrong move, and it's game over. ⚠️  
# </p>

# %%
from typing import List, Dict, Callable, Optional
from dataclasses import dataclass
import itertools

import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision
from torchvision import transforms
from torchvision import datasets
import torch.optim as optim
from transformers import get_scheduler

import timm
from transformers import DistilBertModel, DistilBertConfig, DistilBertTokenizer
from tqdm import tqdm

import matplotlib.pyplot as plt
import json
import os

# %% [markdown]
# ### 🎯 Task 0: The Data Heist  
# 
# To crack the code, you need **data**—the blueprint for training your model. The **Flickr8k dataset** holds thousands of images, each paired with descriptions. It's your only shot at teaching CLIP to understand the world.  
# 
# 🔗 [Download it from Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k) before the police trace your signal.  
# 
# But beware: **Training CLIP from scratch is like leaving the Royal Mint unscathed: very hard** without massive resources. You’ll work with a **subset**, just enough to power the machine.  
# 
# ### 🛠️ The System  
# - **Text Encoder:** Converts captions into embeddings.  
# - **Image Encoder:** Transforms images into a feature space.  
# - **Tokenization:** Breaks sentences into numbers the model can read.  
# 
# Every word. Every pixel. **Synced perfectly.** One mistake, and the machine fails.  
# 
# Below, a **configuration class** defines hyperparameters, and `CLIPDataset` simplifies the chaos. Study it well. **Your survival depends on it.**
# 

# %%
!pip install kaggle
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d adityajn105/flickr8k
!unzip flickr8k.zip -d flickr8k

# %%
@dataclass
class Config:
    images_path: str = "flickr8k/Images" # path to images
    captions_path: str = "flickr8k/captions.txt" # path to captions
    batch_size: int = 32
    epochs: int = 3

    image_encoder: str = 'resnet50'
    image_emb_size: int = 2048
    image_size: int = 224
    image_encoder_lr: float = 1e-4

    text_encoder: str = 'distilbert-base-uncased'
    text_embedding: str = 768
    text_tokenizer: str = 'distilbert-base-uncased'
    max_length: int = 200
    text_encoder_lr: float = 1e-5

    projection_dim: int = 256
    head_lr: float = 1e-3
    weight_decay: float = 1e-3

cfg = Config()

# %%
class CLIPDataset(Dataset):
    def __init__(
        self,
        image_filenames: List[str],
        captions: List[str],
        tokenizer: Callable[[List[str]], Dict[str, torch.Tensor]],
        transform: Optional[Callable[[Image.Image], Image.Image]] = None
    ):
        """
        Initializes the dataset with image filenames, captions, a tokenizer function, and optional image transforms.

        :param image_filenames: List of image file names.
        :param captions: List of captions corresponding to the images.
        :param tokenizer: Function to tokenize captions. It should return a dictionary with tensors.
        :param transform: Optional transform to be applied on images.
        """
        self.image_filenames = image_filenames
        self.captions = captions
        self.tokenizer = tokenizer
        self.transform = transform

        # Tokenize all captions
        self.encoded_captions = tokenizer(
            captions, padding="max_length", truncation=True, max_length=cfg.max_length, return_tensors="pt"
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Retrieves an item from the dataset given an index.

        :param idx: Index of the item to retrieve.
        :return: Dictionary with 'image', 'input_ids', and 'attention_mask' keys.
        """
        # Get encoded caption
        encoded_caption = {
            "input_ids": self.encoded_captions["input_ids"][idx],
            "attention_mask": self.encoded_captions["attention_mask"][idx]
        }

        # Load and process image
        image_path = f"{cfg.images_path}/{self.image_filenames[idx]}"
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Return dictionary with correct keys
        return {
            "image": image,
            "input_ids": encoded_caption["input_ids"],
            "attention_mask": encoded_caption["attention_mask"]
        }

    def __len__(self) -> int:
        """
        Returns the number of items in the dataset.

        :return: Number of items.
        """
        return len(self.captions)


# Load dataset and tokenizer
df = pd.read_csv(cfg.captions_path, sep=',', header=0, names=['image', 'caption'])
df=df[1:]
print(f"Size of original dataset: {df.shape}")
print(df.head())


# Remove duplicate images (keep first occurrence)
df = df.drop_duplicates(subset="image", keep="first")
print(f"Size after deduplication: {df.shape}")

tokenizer = DistilBertTokenizer.from_pretrained(cfg.text_tokenizer)

clip_ds = CLIPDataset(
    image_filenames=df["image"].tolist(),  # Ensure correct list format
    captions=df["caption"].tolist(),
    tokenizer=tokenizer,
    transform=transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
)

# Dataloader
clip_dl = DataLoader(
    clip_ds,
    batch_size=cfg.batch_size,
    shuffle=True
)

# %% [markdown]
# ### 🖼️ **Task 1: The Image Encoder – Your Only Vision**
# 
# The Professor’s voice crackles in your earpiece:  
# 
# *"You need eyes inside the system. The Image Encoder is how you see."*  
# 
# Your mission? **Transform images into code.** CLIP doesn’t just look at pictures—it **understands them**, mapping them into the same world as words.  
# 
# ### 🛠 The Tool: ResNet50  
# You’ll use `timm` to **extract features** from images. No distractions. No classifier heads. Just raw, powerful vision.  
# 
# - **Load the ResNet50 Model** from `timm`, ensuring that it is **pretrained** but without its classification head.  
# - **Freeze the model parameters** so that only the projection layers are trained.  
# - **Modify the last layers** to output a feature vector of size `d` that matches the text embeddings.  
# - **Normalize the image embeddings** so they can be directly compared with text embeddings.
# 
# ### Final Output Shape
#    - Your Image Encoder should return a tensor of shape **$(B, d)$**, where `B` is the batch size and `d` is the embedding dimension.  
# 
# ### ⚠️ The Risk  
# One mistake, and the machine won’t understand the images. **One mistake, and the heist is over.**  
# 
# 💀 **Berlin**: *"I hope you know what you're doing. If this fails, so do we."*  
# 
# 🔥 **Your Move:** Implement the Image Encoder. **No second chances.**
# 

# %%
class ImageEncoder(nn.Module):
    def __init__(self,
                 model_name: str,
                 trainable: bool = False):
        super().__init__()
        self.model = timm.create_model(model_name,pretrained=True,num_classes=0)
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.projection = nn.Linear(cfg.image_emb_size, cfg.projection_dim)

    def forward(self, x: torch.tensor):
        features = self.model(x)
        projected = self.projection(features)
        return F.normalize(projected, p=2, dim=-1)

# %%
img_batch = next(iter(clip_dl))['image']
print(img_batch.shape)

img_encoder = ImageEncoder(model_name=cfg.image_encoder)
img_enc_out = img_encoder(img_batch)

print(img_enc_out.shape)

# %% [markdown]
# ### ✒️ **Task 2: The Text Encoder – Deciphering the Code**
# 
# *"Words are just symbols—until you teach the machine to understand them."*  
# 
# The Text Encoder is your cryptographer, breaking human language into patterns that can be compared with images. **Your tool of choice?** DistilBERT—fast, lightweight, and just as deadly as its bigger counterpart, BERT.  
# 
# ### 🔑 The Codebreaker: DistilBERT  
# Your mission: **convert words into embeddings** that match the image feature space. But first, you must **tokenize** the language—break it down, strip away the noise, and extract the raw meaning.  
# 
# - **Load the Pretrained DistilBERT Model** for efficient text encoding.  
# - **Tokenize input text** to prepare it for embedding.  
# - **Extract the [CLS] token embedding**—the ultimate summary of the sentence.  
# - **Normalize the embeddings** to align with image representations.  
# 
# 
# ### Final Output Shape
#    - Your Text Encoder should return a tensor of shape **$(B, a)$**, where a is the size of the DistilBERT output.  
# 
# ### ⚠️ The Risk  
# Fail here, and CLIP will never understand the connection between words and vision. **Fail here, and you leave the machine blind and deaf.**  
# 
# 💀 **The Professor:** *"Make every word count. This is the most crucial piece of the puzzle."*  
# 
# 🔥 **Your Move:** Implement the Text Encoder. **The system is watching.**
# 

# %%
class TextEncoder(nn.Module):
    def __init__(self,
                 model_name: str = cfg.text_encoder,
                 trainable: bool = False):
        super().__init__()
        self.config = DistilBertConfig.from_pretrained(model_name)
        self.model = DistilBertModel.from_pretrained(model_name, config=self.config)
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.projection = nn.Linear(self.config.dim, cfg.projection_dim)

    def forward(self,
                input_ids: torch.tensor,
                attention_mask: torch.tensor):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        cls_embeddings = last_hidden_state[:, 0, :]
        projected = self.projection(cls_embeddings)
        return F.normalize(projected, p=2, dim=-1)

# %%
for batch in clip_dl:
    break

text_batch = {
    "input_ids": batch["input_ids"],
    "attention_mask": batch["attention_mask"]
}

text_encoder = TextEncoder(model_name=cfg.text_encoder)
text_enc_out = text_encoder(
    input_ids=text_batch["input_ids"],
    attention_mask=text_batch["attention_mask"]
)

print(text_enc_out.shape)

# %% [markdown]
# ### 🎭 **Task 3: Creating CLIP – The Fusion of Sight and Language**
# 
# *"Two worlds. One vision. The machine must learn to see words and read images."*  
# 
# The CLIP architecture is where everything comes together—the **eyes of the machine** (Image Encoder) and its **mind** (Text Encoder) must now communicate in a shared feature space. But there’s a problem…  
# 
# 👁️ **Images and text speak different languages.**  
# 🧠 **Their embeddings live in different dimensions.**  
# ⚡ **The solution? Projection Heads—the bridge between worlds.**  
# 
# ### 🔥 The Core Components of CLIP  
# 
# Your **CLIPModel** consists of four key pieces:  
# 
# 1️⃣ **Text Encoder** – Converts raw sentences into powerful numerical embeddings.  
# 2️⃣ **Image Encoder** – Extracts deep visual features and transforms them into a dense vector.  
# 3️⃣ **Text Projection Head** – Projects text embeddings into a shared space.  
# 4️⃣ **Image Projection Head** – Maps image embeddings to align with text embeddings.  
# 
# The **Projection Heads** are crucial—they ensure that both text and images are represented in the **same feature space**. Without them, CLIP wouldn’t be able to compare words and pictures directly.  
# 
# ### 🚨 The Stakes  
# 
# 💀 **The Professor:** *"If the system cannot compare words to images, it cannot reason. If it cannot reason, it cannot understand."*  
# 
# 🔥 **Your Move:** Implement CLIP. **The fusion must be seamless.**

# %%
class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim: int, proj_dim: int):
        super().__init__()
        # TODO: Initialize layers for projecting input embeddings and applying normalization.
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim)
        )
        if embedding_dim != proj_dim:
            self.residual_adjust = nn.Linear(embedding_dim, proj_dim)
        else:
            self.residual_adjust = nn.Identity()


    def forward(self, x: torch.Tensor):
        # TODO: Implement forward pass with projection, activation, residual connection, and normalization.
        projected = self.projection(x)
        projected += self.residual_adjust(x)
        return F.normalize(projected, p=2, dim=1)

# %%
class ProfessorCLIP(nn.Module):
    def __init__(self,
                 cfg: Config = cfg):
        super().__init__()
        self.image_encoder = ImageEncoder(model_name=cfg.image_encoder)
        self.text_encoder = TextEncoder(model_name=cfg.text_encoder)
        self.image_projection = ProjectionHead(embedding_dim=cfg.projection_dim,  proj_dim=cfg.projection_dim)
        self.text_projection = ProjectionHead( embedding_dim=cfg.projection_dim,  proj_dim=cfg.projection_dim )

    def forward(self,
                x: dict):
        image_features = self.image_encoder(x['image'])
        text_features = self.text_encoder( input_ids=x['input_ids'],attention_mask=x['attention_mask'])
        image_embeddings = self.image_projection(image_features)
        text_embeddings = self.text_projection(text_features)
        return { 'image_embeddings': image_embeddings,'text_embeddings': text_embeddings}

# %% [markdown]
# ### 🎭 **Task 4. The Contrastive Loss – The Ultimate Game of Deception**
# 
# In the grand heist of **ProfessorCLIP**, deception is key. The model must **learn to distinguish allies from imposters**, identifying which image-text pairs are a perfect match and which are cleverly planted distractions. But how do we train it to see through the deception?  
# 
# Enter the **Contrastive Loss**—the **ultimate interrogation technique**. This loss function forces our model into a high-stakes game where only the strongest associations survive. The idea is simple yet ruthless:  
# - **Correct pairs** (true matches) are rewarded by bringing their embeddings **closer together** in the shared feature space.  
# - **False pairs** (decoys) are punished, forcing their embeddings to **drift apart**, preventing false identifications.  
# 
# At the heart of this method is the **logits matrix**, where every text embedding is tested against every image embedding. The model must learn that the **true match belongs to the diagonal**—anything else is a **trap**.  
# 
# ### 🔴 Your Mission:  
# - Implement the **contrastive loss function**—the keystone of our operation.  
# - **Balance the forces**—push the mismatches apart while pulling the real pairs together.  
# 
# This is the **lie detector test** of the heist. Get it right, and ProfessorCLIP will never be fooled. Get it wrong… and the whole operation collapses. No pressure. 🚨🔥  
# 

# %%
def contrastive_loss(image_features, text_features, temperature=0.08):
    """
    Computes the contrastive loss for CLIP using cosine similarity.

    :param image_features: Normalized image embeddings (B, D)
    :param text_features: Normalized text embeddings (B, D)
    :param temperature: Softmax temperature scaling factor
    :return: Loss value
    """
    batch_size = image_features.shape[0]
    target_indices = torch.arange(batch_size, device=image_features.device)
    scaled_similarities = torch.matmul(image_features, text_features.T) / temperature
    image_to_text_loss = F.cross_entropy(scaled_similarities, target_indices)
    text_to_image_loss = F.cross_entropy(scaled_similarities.T, target_indices)
    total_loss = (image_to_text_loss + text_to_image_loss) / 2.0
    return total_loss

# %% [markdown]
# ### **🏴‍☠️ Task 5. Training "ProfessorCLIP" – The Grand Heist Begins!**
# 
# The pieces are in place. Our **ProfessorCLIP** model is built, the **text and image encoders** are ready, and the **projection heads** are locked in. Now, it’s time to execute the perfect heist—training the model to **crack the ultimate vault: multimodal understanding**.  
# 
# Just like in *Money Heist*, where every crew member has a **specific role**, each component of our model needs **precise optimization**. The **learning rates must be tailored**, ensuring that each part—whether it’s the encoders or the projection heads—evolves at the right pace. A reckless approach could mean **blowing our cover** (a bad loss curve), while a careful strategy ensures **seamless execution** (optimal convergence).  
# 
# ### 🔴 Your Mission:  
# - Complete the **training function** so that our ProfessorCLIP learns the **perfect synchronization** between text and images.  
# - **Plot the loss curve** - the machine needs a **clean, hockey-stick drop**, proving that the model is learning.  
# - **Tweak the setup** at your own risk—freeze/unfreeze encoders, adjust training epochs, but remember: in a heist, precision is everything.  
# 
# Time is ticking. The plan is in motion. Will you make ProfessorCLIP a legend or leave it behind as a failed operation? 🚨🔥  
# 
# ### Training Time: ~30 minutes on GPU

# %%
def move_tensors_to_device(d: dict, device: torch.device) -> dict:
    """
    Helper function for moving tensors inside (nested) dictionaries to a target device - not necessary to use but can be useful depending on implementation

    :param d: Dictionary with potential nested dictionaries and tensors.
    :param device: The device to move tensors to (e.g., torch.device('cuda:0') or torch.device('cpu')).
    :return: A new dictionary with tensors moved to the specified device.
    """
    new_dict = {}
    for k, v in d.items():
        if isinstance(v, dict):
            # Recursively process nested dictionaries
            new_dict[k] = move_tensors_to_device(v, device)
        elif isinstance(v, torch.Tensor):
            # Move tensors to the device
            new_dict[k] = v.to(device)
        else:
            # For non-tensor, non-dict items, just copy them as is
            new_dict[k] = v
    return new_dict

# %%
model = ProfessorCLIP(cfg)
cfg.image_encoder_lr = 5e-5
cfg.text_encoder_lr = 2e-5
cfg.head_lr = 5e-4
cfg.weight_decay = 1e-2
params = [
    {"params": model.image_encoder.parameters(), "lr": cfg.image_encoder_lr},
    {"params": model.text_encoder.parameters(), "lr": cfg.text_encoder_lr},
    {"params": itertools.chain(
        model.image_projection.parameters(), model.text_projection.parameters()
    ), "lr": cfg.head_lr, "weight_decay": cfg.weight_decay}
]

optimizer = optim.AdamW(params)
epochs = 15 # DO NOT CHANGE
scheduler = get_scheduler( name="cosine",   optimizer=optimizer, num_warmup_steps=len(clip_dl),   num_training_steps=len(clip_dl) * epochs)


device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# %%
# Train the model
loss_history = []
for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    progress_bar = tqdm(clip_dl, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
    for batch in progress_bar:

        batch = move_tensors_to_device(batch, device)
        optimizer.zero_grad()
        outputs = model(batch)
        image_emb = outputs['image_embeddings']
        text_emb = outputs['text_embeddings']
        loss = contrastive_loss(image_emb, text_emb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        epoch_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item()})

    avg_epoch_loss = epoch_loss / len(clip_dl)
    loss_history.append(avg_epoch_loss)
    print(f"Epoch {epoch + 1}/{epochs} - Average Loss: {avg_epoch_loss:.4f}")

# %%
# Plot the loss curve
plt.figure(figsize=(10, 6))
plt.plot(loss_history, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.grid(True)
plt.show()

# %% [markdown]
# ### 🎯 **Task 6: The Grand Finale – Zero-Shot Classification**  
# 
# The heist is almost complete. The blueprint is drawn, the vault is cracked, and now **ProfessorCLIP** must prove its worth. In this final showdown, the model will attempt its **ultimate trick**: classifying images **without ever seeing labeled examples before.**  
# 
# This is where **Zero-Shot Classification** comes into play. Like a mastermind who instantly recognizes a disguise, **ProfessorCLIP** must compare an image against textual class descriptions and pick the most probable match **without explicit training** on the categories.  
# 
# ### 🏆 Your Task:  
# - Design a function to evaluate the model’s capacity for classifying unseen images.  
# - Convert textual descriptions into a structured format and refine the image input.  
# - Generate distinct feature representations for both text and image.  
# - Establish a metric to assess the relationship between the two modalities.  
# - Identify the best-aligned category and return the predicted class index.  
# 
# With this, the operation reaches its climax. If **ProfessorCLIP** succeeds, it will **outsmart conventional classifiers**, proving that true intelligence needs no labeled examples. **One image. One set of descriptions. One chance.**  
# 
# This is the moment of truth. 🃏🔥  
# 

# %%
def classify(clip_model: nn.Module,
                       tokenizer: Callable[[List[str]], Dict[str, torch.Tensor]],
                       img: Image.Image,
                       class_descriptions: List[str],
                       transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
                       device: str = "cuda") -> int:
    """
    Perform zero-shot classification on a single image using textual class descriptions.

    :param clip_model: Custom CLIP-like model.
    :param tokenizer: Tokenizer function for text.
    :param img: A single PIL image.
    :param class_descriptions: List of textual prompts.
    :param transform: Image transform pipeline.
    :param device: "cuda" or "cpu".
    :return: Index of the predicted class.
    """
    clip_model.eval()
    img = img.convert("RGB")
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    with torch.no_grad():
        img_tensor = transform(img).unsqueeze(0).to(device)
        image_features = clip_model.image_encoder(img_tensor)
        image_embeddings = clip_model.image_projection(image_features)
        text_inputs = tokenizer(class_descriptions,padding='max_length',truncation=True,max_length=cfg.max_length,  return_tensors='pt' )
        input_ids = text_inputs['input_ids'].to(device)
        attention_mask = text_inputs['attention_mask'].to(device)
        text_features = clip_model.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embeddings = clip_model.text_projection(text_features)
        logits = (image_embeddings @ text_embeddings.T) / 0.08
        predicted_class = logits.argmax(dim=1).item()

    return predicted_class

# %%
# from google.colab import drive
# drive.mount('/content/drive')

# %%
print("hello")

# %%
# torch.save(model, "model_full.pth")

# %% [markdown]
# ### ⚡ **Task 7: Face the Ultimate Test** ⚡  
# 
# The machine has spoken. It is time to prove your model’s worth.  
# 
# 🔹 **Summon the unseen dataset**—a true measure of its learning. This has been provided to you.
# 🔹 **Feed it to the model** - let it decipher patterns never encountered before.  
# 🔹 **Gauge its accuracy** - does it stand tall or falter in uncertainty?  
# 
# This is the moment of reckoning. Load the test dataset. Let the evaluation begin.  

# %%
# model=torch.load("model_full.pth")

# %%
# Load the dataset, perform zero shot classificiation and match the predicted class to the true label

transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

device = "cuda" if torch.cuda.is_available() else "cpu"

# test images path
directory_path = "/content/drive/MyDrive/test_images/"

# Load JSON file
json_path = "captions.json"
with open(json_path, "r") as f:
    json_data = json.load(f)

# Get all image filenames (sorted for consistency)
from natsort import natsorted
image_filenames = natsorted(os.listdir(directory_path))

# Initialize counters
correct_predictions = 0
total_images = len(image_filenames)

# Loop over images
for idx, filename in enumerate(image_filenames):
    image_path = os.path.join(directory_path, filename)

    # Open image
    img = Image.open(image_path).convert("RGB")

    # Extract labels and ground truth index from JSON data
    labels = json_data[idx]["labels"]
    actual_index = json_data[idx]["index"]

    # Display the image
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Image {idx+1}: {filename}")
    plt.show()

    # Classify using CLIP model
    predicted_index = classify(model, tokenizer, img, labels, transform=transform)

    print(f"Predicted: {labels[predicted_index]}, Actual: {labels[actual_index]}")

    # Compare predicted index with actual index
    if predicted_index == actual_index:
        correct_predictions += 1
    else:
        print("Incorrect prediction!")

    print("-" * 50)

# Calculate overall accuracy
accuracy = (correct_predictions / total_images) * 100
print(f"Accuracy: {accuracy:.2f}%")

# %% [markdown]
# ### 🎯 **The Final Verdict: Victory or Defeat?** 🎯  
# 
# The time has come to judge your model’s strength. Will it rise to glory or crumble under scrutiny?  
# 
# 🔹 **Compute the accuracy**—every correct prediction counts.  
# 🔹 **Compare it to the threshold**—the ultimate challenge.  
# 🔹 **Decide your fate**—did you conquer, or did the machine defeat you?  
# 
# Let the final test begin!  
# 

# %%
print(f"Accuracy: {accuracy:.2f}%")

if accuracy >= 85:
        print("🏆 Victory! The machine bows before you. 🏆")

else:
    print("💀 Defeat! The machine remains undefeated. 💀")


