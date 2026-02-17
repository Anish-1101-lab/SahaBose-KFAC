import math

class SahaScheduler:
    """Cosine warmup schedule for the Saha annealing parameter alpha."""
    
    def __init__(self, alpha_min: float = 0.3, alpha_max: float = 1.0, warmup_steps: int = 1000):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.warmup_steps = warmup_steps
        
    def get_alpha(self, step: int) -> float:
        """
        Returns alpha_t via cosine warmup from alpha_min to alpha_max.
        
        Args:
            step: Current optimization step.
            
        Returns:
            Interpolated alpha value.
        """
        if step >= self.warmup_steps or self.warmup_steps == 0:
            return self.alpha_max
            
        # Cosine interpolation: 0 -> alpha_min, warmup_steps -> alpha_max
        phase = float(step) / float(self.warmup_steps) * math.pi
        progress = 0.5 * (1 - math.cos(phase))
        
        return self.alpha_min + (self.alpha_max - self.alpha_min) * progress
