# Pipeline architecture

```mermaid
flowchart LR
  A[01 Scraping] --> B[02 Cleaning] --> C[03 Summarization] --> D[04 Processed data]
  D --> E[05 Features and embeddings] --> F[06 Clustering] --> G[07 Cluster labeling]
  G --> H[08 Model training] --> I[09 Evaluation]
```

This diagram describes the PRD workflow. The recovered implementation and evidence are documented separately; unverified stages remain marked as such.
