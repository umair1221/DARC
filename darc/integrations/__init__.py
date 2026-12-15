"""Model integrations. Each module is imported on demand and only touches its own model library.

    sana_wm  SANA-WM (NVlabs/Sana): wraps the Stage-1 transformer forward.
    cosmos   Cosmos-Predict2.5: wraps the post-CFG guided velocity of the rectified-flow sampler.
    window   Sliding-window and diffusion-forcing models (MiniWorld, Astra): one decision per window step.
"""
