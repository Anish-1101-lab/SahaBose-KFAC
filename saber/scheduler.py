import math

class SahaScheduler:
    def __init__(self, alpha_min: float = 0.3, alpha_max: float = 1.0, warmup_steps: int = 1000):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.warmup_steps = warmup_steps
        
    def get_alpha(self, step: int) -> float:
        """
        Cosine damping schedule (or similar) as per paper.
        "Cosine/Exp warmup to 1.0"
        
        Let's implement a cosine warmup from min to max.
        """
        if step >= self.warmup_steps:
            return self.alpha_max
            
        # Cosine interpolation
        # step 0 -> alpha_min
        # step warmup -> alpha_max
        # phase goes from 0 to pi
        if self.warmup_steps == 0:
            return self.alpha_max
            
        phase = float(step) / float(self.warmup_steps) * math.pi
        # cos(0) = 1, cos(pi) = -1
        # we want range [0, 1] -> 0.5 * (1 - cos(phase))
        progress = 0.5 * (1 - math.cos(phase))
        
        # Actually paper says "Cosine/Exp warmup to 1.0".
        # Let's interpret "warmup to 1.0" as going from alpha_min to 1.0.
        # Actually usually cosine decay goes from 1 to 0. Warmup goes from 0 to 1.
        # This implementation does min + (max-min) * progress
        
        return self.alpha_min + (self.alpha_max - self.alpha_min) * progress
