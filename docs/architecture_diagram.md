# System Architecture Diagram

This document provides the High-Level System Architecture Diagram for the Sign Language Alphabet Recognizer. 

```mermaid
graph TD
    subgraph "Input Layer"
        A[Live Camera Feed] -->|Video Frames| B(Frame Extraction)
        A2[Static Image Upload] --> B
    end

    subgraph "Preprocessing Pipeline"
        B --> C{Hand Detection}
        C -->|e.g., MediaPipe| D[Region of Interest Extraction]
        D --> E[Image Normalization & Resizing]
    end

    subgraph "Machine Learning Core"
        E --> F[Feature Extraction Layer]
        F --> G[Classification Layer CNN / Deep Learning]
    end

    subgraph "Output & Presentation"
        G --> H{Confidence Thresholding}
        H -->|Above Threshold| I[Map to Alphabet A-Z]
        H -->|Below Threshold| J[Ignore / Background]
        I --> K[User Interface / Text Display]
    end
    
    style A fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    style A2 fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    style C fill:#fff3e0,stroke:#ff9800,stroke-width:2px
    style E fill:#fff3e0,stroke:#ff9800,stroke-width:2px
    style F fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px
    style G fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px
    style K fill:#e8f5e9,stroke:#4caf50,stroke-width:2px
```
