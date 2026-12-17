def attack_budget(config, epoch):
    """Return the training Linf radius and FGSM step in [0, 1] pixel units."""
    train = config['train']
    epsilon, alpha = train['epsilon'] / 255, train['alpha'] / 255
    schedule = config.get('attack_schedule', {})
    if schedule.get('enabled', False):
        scale = min(epoch / schedule['warmup_epochs'], 1.0)
        start = schedule.get('start_fraction', 0.0)
        scale = start + (1 - start) * scale
        epsilon *= scale
        alpha *= scale
    return epsilon, alpha
