# Reproducibility

1. Provide the excluded datasets through a private, configurable path.
2. Create an environment from the recovered dependency files.
3. Review API variables in `.env.example`; never commit secrets.
4. Run individual stage entry points after a small synthetic smoke test.
5. Do not start full training or paid API jobs without approval.
