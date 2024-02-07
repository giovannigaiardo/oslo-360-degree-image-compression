import os, re
from collections import OrderedDict
from urllib.request import urlretrieve
from compressai.zoo.image import model_urls
import torch
# 3x3 weight indices after flattening
# 012
# 345
# 678
# New weight structure: C(0) SW(1), W(2), NW(3), N(4), NE(5), E(6), SE(7) and S(8)
HEALPIX_ORDER = [4, 6, 3, 0, 1, 2, 5, 8, 7]
MODELS_PRETRAINED = {
    'factorizedPrior': 'bmshj2018-factorized',
    'scaleHyperprior': 'bmshj2018-hyperprior',
    'meanScaleHyperprior': 'mbt2018-mean',
}


def download_pretrained_model(model_name:str, lmbda:float, q:int, foldername_pretrained:str):
    """Get pretrained model from CompressAI

    Args:
        model_name (str): name of the model from [SphereFactoriziedPrior, SphereScaleHyperprior, SphereMeanScaleHyperprior]
        lmbda (float): lambda value
        q (int): quality parameter
        foldername_pretrained (str): path to folder to save the pretrained model
    """
    model_key = model_name.split('Sphere')[-1]
    model_key = model_key[0].lower() + model_key[1:]
    assert model_key in MODELS_PRETRAINED, f"model_key={model_key} is not avaliable in pretrained models"
    fp_pretrained = os.path.join(foldername_pretrained, f"{model_key}_pretrained_lambda_{lmbda:.4f}_q_{q}.pth.tar")
    if not os.path.isfile(fp_pretrained):
        url_pretrained = model_urls[MODELS_PRETRAINED[model_key]]['mse'][q]
        print(f"Downloading pretrained model from {url_pretrained}")
        os.makedirs(foldername_pretrained, exist_ok=True)
        urlretrieve(url_pretrained, fp_pretrained)
    return fp_pretrained

def rearange_weights(weights):
    'Rearange 3x3 conv weights to healpix weights (ch_out,ch_in,3,3)->(9,ch_in,ch_out)'
    if weights.shape[-2:] != (3,3):
        raise ValueError("Weights must be 3x3")
    new_weights = weights.flatten(-2,-1)
    new_weights = new_weights[:,:,HEALPIX_ORDER]
    new_weights = new_weights.swapaxes(0,2)
    return new_weights

def transform_state_dict(state_dict:dict):
    """
    Adapt the state dict from a model pretrained on plain images to the corresponding sphere state dict
    """
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        match = re.search(r"^(.*)\.([0-9]+)\.(weight|bias|beta|gamma)(_reparam.)?(pedestal|lower_bound.bound)?", key)
        if match:
            # example: groups = (g_a, 0, bias, None, None)
            model, i, param, suffix1, suffix2 = match.groups()
            new_key = f"{model}.{int(i)//2}."
            if param in ['weight', 'bias']:
                new_key += f"list_conv.0.{param}"
            else:
                new_key += f"activation.{param}"
                if suffix1 is not None:
                    new_key += f"{suffix1}{suffix2}"
            if param in ['weight', 'bias']:
                if param == 'bias':
                    new_state_dict[new_key] = value
                if (param == 'weight') and ('_s' in model) and (model+i != 'h_s4'): # in and out channels swapped
                    value = value.swapaxes(0,1)
                if model+i not in ['h_a0', 'h_s4']: # 5x5 conv add second conv
                    if param == 'weight': # cut out center 3x3 weights for first conv
                        new_state_dict[new_key] = rearange_weights(value[:,:,1:4,1:4])
                    new_key = new_key.replace('list_conv.0', 'list_conv.1')
                    if param == 'bias': # take bias for both convs
                        new_state_dict[new_key] = value
                    else: # 5x5 weights for second conv
                        ch_out, ch_in = value.shape[:2]
                        new_weights = torch.zeros(ch_out, ch_out, 3, 3, device=value.device, dtype=value.dtype)
                        for c in range(ch_out):
                            for y in range(3):
                                for x in range(3):
                                    value_crop = value[c,:,y:y+3,x:x+3].mean(1)
                                    new_weights[c,c,y,x] = value_crop.mean((-2,-1))
                        new_state_dict[new_key] = rearange_weights(new_weights)
                elif param=='weight': # 3x3 conv only rearange weights
                    new_state_dict[new_key] = rearange_weights(value)
            else: # only rename gamma and beta keys
                new_state_dict[new_key] = value
            continue
        match = re.search(r"(entropy_bottleneck._)(matrices|biases|factors)\.([0-9]*)$", key)
        if match:
            renaming = {'matrices': 'matrix','biases': 'bias','factors': 'factor'}
            prefix, var_name, i = match.groups()
            new_key = f"{prefix}{renaming[var_name]}{i}"
            new_state_dict[new_key] = value
            continue
        # don't change key value pair for any other case
        new_state_dict[key] = value
    return new_state_dict
