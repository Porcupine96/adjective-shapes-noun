import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from himalaya.ridge import RidgeCV
from himalaya.backend import set_backend
from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # NOTE: disable MPS backend for now because of numerical instability issues
    # if torch.backends.mps.is_available():
    #     return torch.device("mps")
    return torch.device("cpu")


def load_gpt2_model(device, model="gpt2-xl"):
    tokenizer = GPT2Tokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "left"
    model = GPT2Model.from_pretrained(model)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def load_gpt2_lm_model(device, model="gpt2-xl"):
    tokenizer = GPT2Tokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "left"
    model = GPT2LMHeadModel.from_pretrained(model)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def setup_backend():
    device = get_device()

    if device.type == "cuda":
        backend = set_backend("torch_cuda")
        return backend, device

    backend = set_backend("numpy")
    return backend, device


def extract_embeddings_batch(texts, model, tokenizer, device, pooling="last_hidden_state"):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

        if isinstance(pooling, int):
            hidden_states = outputs.hidden_states[pooling]
        elif pooling == "last_hidden_state":
            hidden_states = outputs.last_hidden_state
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")

        embeddings = hidden_states[:, -1, :]

    return embeddings.cpu().numpy()


def create_model(alphas=None, cv=5, pca_components=50):
    if alphas is None:
        alphas = np.logspace(3, 12, 20)

    solver_params = {
        "n_targets_batch": 100,
        "n_alphas_batch": 5,
    }

    print(f"Using alphas: {alphas}")

    ridge_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components)),
            ("ridge", RidgeCV(alphas=alphas, cv=cv, solver="svd", solver_params=solver_params)),
        ]
    )

    model = TransformedTargetRegressor(regressor=ridge_pipeline, transformer=StandardScaler())

    return model
