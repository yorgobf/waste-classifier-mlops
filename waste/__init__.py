"""Shared code used by BOTH training (ml/) and serving (backend/).

Anything that must behave identically at training and inference time (class labels,
image preprocessing) lives here, so the two sides can never drift apart.
"""
