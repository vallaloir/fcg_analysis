# DETR head

An adapted Detection Transformer (DETR) detects S1 and S2 event onsets from frozen SOTER or MOMENT embeddings or generates the latter if not present. MOMENT model is always loaded when training its pipeline or evaluation event if the embeddings are used and missing embeddings are computed if necessary.

| Module | Responsibility |
|--------|----------------|
| [backbone.py](backbone.py) | Class to generate or load the frozen MOMENT embeddings, project them to smaller hidden dimensions if necessary, and upsample from patch-level to sample-level if required |
| [detr_head.py](detr_head.py) | Class with the transformer architecture, the two prediction multilinear perceptron (MLP) heads, the temporal positional encoding, and the forward step. Contains also the loss function |
| | |

The backbone takes in the windowed preprocessed data, generates or loads the embeddings, and projects them or upsamples them as instructed with the parameters. Its forward step outputs the embeddings with each window of a subject being a separate batch (i.e. top dimension) instead of the second dimension. This is necessary for the DETR head and happens within its forward step.

The DETR head then applies the temporal positional encoding if required to the (projected and/or upsampled) hidden dimensions from backbone and passess them through the transformer architecture. Then, the two heads predict the type and temporal location of the events (or lack of them, i.e. no-events). The classification head, a simple MLP, predicts whether it is a S1, S2, or no-event. The temporal head, two MLPs with a GELU activation in between and passing it through a sigmoid layer at the end, predicts the normalised sample (or patch if MOMENT is not upsampled) in which the event occurs.

The loss function matches the prediction events in a window to those target events that reduce the cost the maximum using the Hungarian algorithm. The Hungarian algorithm calculates the cost by summing the weighted temporal (MAE) and classification (logits) losses. After the event matches are found, the actual loss is calculated also as a weighted average of the classification (cross-entropy) and temporal (L1) losses. The temporal loss in this case is only calculated between matched predicted and target events that both are not no-events (i.e. both are S1 or S2, they do not need to be the same). The weights for the no-event class and the temporal loss are adjustable via parameters with the default being 1 and 5, respectively (not producing the best results). The S1 and S2 weights are always 1.

The Hungarian algorithm uses 1 and 5 as default classification and temporal weights, respectively. However, the loss function can gradually reduce the temporal weight to try to facilitate event matches (i.e. S1 or S2 events) in the initial epochs. This initial reduction of the temporal weight in the Hungarian algorithm has shown some improvement in some cases, especially when the no-event classification weight is 1 or larger. In some cases, even with it event matches cannot be found.

## Embeddings

SOTER embeddings need to be in the expected format: download the cache according to the [cardiac embedding README](src/soter/cardiac_embedding_index/README.md) and copy the `feature_cache` directory into a new created directory named `.soter_cache` at the top level of the project. Warning: it requires over 40 GB of storage available in your machine.

The MOMENT embeddings are also distributed via [Google Drive](https://drive.google.com/file/d/1iwuVUyWjh5nkFtL7F-cuSOVnRM9sOvlP/view?usp=drive_link) only. Download them and put the extracted directory at the top level of the project with the default name `.frozen_moment_cache_0.512s_0.5`.