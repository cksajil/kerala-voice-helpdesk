| model | k | set | n | hit@1 | hit@3 | MRR@10 | graph hit@1 | search p50 / p90 s | +RAM MB |
|---|---|---|---|---|---|---|---|---|---|
| Alibaba-NLP/gte-multilingual-reranker-base | 5 | answer_eval | 73 | 50 | 66 | 0.802 | 51 | 4.466 / 5.547 | 1994 |
| Alibaba-NLP/gte-multilingual-reranker-base | 5 | v1 | 24 | 15 | 23 | 0.795 | 18 | 4.466 / 5.547 | 1994 |
| Alibaba-NLP/gte-multilingual-reranker-base | 5 | all | 97 | 65 | 89 | 0.801 | 69 | 4.466 / 5.547 | 1994 |
| Alibaba-NLP/gte-multilingual-reranker-base | 10 | answer_eval | 73 | 50 | 66 | 0.802 | 49 | 4.474 / 5.42 | 24 |
| Alibaba-NLP/gte-multilingual-reranker-base | 10 | v1 | 24 | 15 | 23 | 0.795 | 17 | 4.474 / 5.42 | 24 |
| Alibaba-NLP/gte-multilingual-reranker-base | 10 | all | 97 | 65 | 89 | 0.801 | 66 | 4.474 / 5.42 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-reranker-v2-m3 | 5 | answer_eval | 73 | 62 | 70 | 0.9 | 56 | 12.143 / 15.101 | 832 |
| BAAI/bge-reranker-v2-m3 | 5 | v1 | 24 | 21 | 24 | 0.938 | 20 | 12.143 / 15.101 | 832 |
| BAAI/bge-reranker-v2-m3 | 5 | all | 97 | 83 | 94 | 0.909 | 76 | 12.143 / 15.101 | 832 |
| BAAI/bge-reranker-v2-m3 | 10 | answer_eval | 73 | 62 | 70 | 0.9 | 56 | 9.913 / 14.112 | -1327 |
| BAAI/bge-reranker-v2-m3 | 10 | v1 | 24 | 21 | 24 | 0.938 | 20 | 9.913 / 14.112 | -1327 |
| BAAI/bge-reranker-v2-m3 | 10 | all | 97 | 83 | 94 | 0.909 | 76 | 9.913 / 14.112 | -1327 |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 5 | answer_eval | 73 | 60 | 67 | 0.876 | 56 | 1.092 / 1.313 | 850 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 5 | v1 | 24 | 17 | 23 | 0.828 | 19 | 1.092 / 1.313 | 850 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 5 | all | 97 | 77 | 90 | 0.864 | 75 | 1.092 / 1.313 | 850 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 10 | answer_eval | 73 | 60 | 67 | 0.876 | 55 | 1.089 / 1.301 | -190 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 10 | v1 | 24 | 17 | 23 | 0.828 | 19 | 1.089 / 1.301 | -190 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 10 | all | 97 | 77 | 90 | 0.864 | 74 | 1.089 / 1.301 | -190 |
|---|---|---|---|---|---|---|---|---|---|
| none | 10 | answer_eval | 73 | 64 | 69 | 0.909 | 60 | 0.079 / 0.099 | 0 |
| none | 10 | v1 | 24 | 19 | 23 | 0.885 | 20 | 0.079 / 0.099 | 0 |
| none | 10 | all | 97 | 83 | 92 | 0.903 | 80 | 0.079 / 0.099 | 0 |
