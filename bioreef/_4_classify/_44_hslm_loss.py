"""
HSLM loss: species cross-entropy plus genus and family terms on the MARGINALIZED
species distribution (D6a: loss "ce" + hslm, weights family 3 / genus 2 / species 1).

    p_genus[b, g]  = sum_{s : genus(s)=g}  p_species[b, s]
    p_family[b, f] = sum_{s : family(s)=f} p_species[b, s]

    L = w_species * CE(species) + w_genus * NLL(p_genus) + w_family * NLL(p_family)

A within-genus confusion barely moves the genus term; a cross-family mistake drives
the family term hard, so coarse errors cost more. One head, no per-level classifiers.
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSLMLoss(nn.Module):
    def __init__(self, species_to_genus: Sequence[int], species_to_family: Sequence[int],
                 family_weight: float = 3.0, genus_weight: float = 2.0, species_weight: float = 1.0,
                 eps: float = 1e-8):
        super().__init__()
        self.register_buffer("species_to_genus", torch.as_tensor(species_to_genus, dtype=torch.long))
        self.register_buffer("species_to_family", torch.as_tensor(species_to_family, dtype=torch.long))
        self.num_genera = int(max(species_to_genus)) + 1
        self.num_families = int(max(species_to_family)) + 1
        self.w_species, self.w_genus, self.w_family = species_weight, genus_weight, family_weight
        self.eps = eps

    @staticmethod
    def _marginalize(p_species, mapping, num_groups):
        """Sum species probs (B,S) into their parent groups -> (B, num_groups)."""
        p = p_species.new_zeros(p_species.shape[0], num_groups)
        return p.scatter_add_(1, mapping.unsqueeze(0).expand(p_species.shape[0], -1), p_species)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        species_loss = F.cross_entropy(logits, targets)
        # float32 on purpose: under AMP a small species prob underflows to 0 in fp16 and
        # log() -> -inf. eps=1e-8 is below fp16's smallest normal, so the clamp alone can't help.
        p_species = F.softmax(logits.float(), dim=1)
        p_genus = self._marginalize(p_species, self.species_to_genus, self.num_genera)
        p_family = self._marginalize(p_species, self.species_to_family, self.num_families)
        genus_loss = F.nll_loss(torch.log(p_genus.clamp_min(self.eps)), self.species_to_genus[targets])
        family_loss = F.nll_loss(torch.log(p_family.clamp_min(self.eps)), self.species_to_family[targets])
        return self.w_species * species_loss + self.w_genus * genus_loss + self.w_family * family_loss
