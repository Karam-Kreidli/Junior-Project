"""
Taxonomy: the class key, the placeholder filter and the species -> genus -> family tree.

Used by the split (which species become classes), the HSLM loss and the metrics
(genus/family of each class) and, at inference, by the per-fish verdict (genus/family
fallback). One module, so training and inference agree on every name.
"""

import re

import pandas as pd

_PLACEHOLDER_SPECIES = {
    "unidentified", "fish", "unknown", "unidentifiable", "other", "spp",
    "sp", "unidentified fish", "unknown fish", "indet", "incertae sedis",
}
# Open-nomenclature epithets that are not a determinate species: sp / sp. / sp1 / spp / spp.,
# cf. / aff. (tentative), indet. Matched as a whole token or a leading qualifier.
_SP_PATTERN = re.compile(
    r"^(sp|spp)\.?\s*\d*$"
    r"|^(cf|aff|indet)\.?(\s|$)"
    r"|\b(cf|aff)\.\s",
    re.IGNORECASE,
)

# Known errors in the OzFish metadata, fixed wherever a name is built.
_GENUS_FIX = {
    "pterocaesio": "Pterocaesio",   # lowercase variant
    "Epinephalis": "Epinephelus",   # misspelling
}
_FAMILY_FIX = {
    "Epinephelus faveatus": "Serranidae",   # listed under Percichthyidae in the source
}


def is_placeholder_species(name) -> bool:
    """True for labels that are not a determinate species (sp., cf., unidentified, ...)."""
    if not isinstance(name, str):
        return True
    s = name.strip().lower()
    return s in _PLACEHOLDER_SPECIES or bool(_SP_PATTERN.search(s))


def canonical_genus(genus) -> str:
    g = genus.strip() if isinstance(genus, str) else ""
    return _GENUS_FIX.get(g, g)


def canonical_family(binomial_name, family) -> str:
    f = family.strip() if isinstance(family, str) else ""
    return _FAMILY_FIX.get(binomial_name, f)


def binomial(genus, species) -> str:
    """The class key: 'Genus epithet'. Never the bare epithet: 49 OzFish epithets are shared
    across genera (e.g. 'niger' in 5 genera), which a bare key would merge into one class.
    A species column that already holds the binomial is kept as is."""
    g = canonical_genus(genus)
    s = species.strip() if isinstance(species, str) else ""
    if not g or s.startswith(g + " "):
        return s
    return f"{g} {s}".strip()


def has_taxonomy(csv_path: str) -> bool:
    return {"genus", "family"} <= set(pd.read_csv(csv_path, nrows=0).columns)


def get_taxonomy_tree(csv_path: str) -> dict:
    """{binomial: {'genus', 'family', 'species'}} from the metadata CSV.

    A binomial listed under two different genera/families is an error in the metadata
    and stops the run rather than silently keeping one of them. A dataset with species
    labels only gets each species as its own genus and family: hierarchical distance is
    then 0 (right) or 3 (wrong) and genus/family accuracy equal top-1."""
    df = pd.read_csv(csv_path)
    if not {"genus", "family"} <= set(df.columns):
        return {s.strip(): {"genus": s.strip(), "family": s.strip(), "species": s.strip()}
                for s in df["species"].dropna().astype(str)}
    tree = {}
    for g, s, f in df.dropna(subset=["species", "genus", "family"])[["genus", "species", "family"]].itertuples(index=False):
        name = binomial(g, s)
        entry = {"genus": canonical_genus(g), "family": canonical_family(name, f), "species": name}
        if name in tree and tree[name] != entry:
            raise ValueError(f"conflicting taxonomy for '{name}': {tree[name]} vs {entry}. "
                             "Fix the metadata CSV.")
        tree[name] = entry
    return tree


def taxonomy_maps(idx_to_sp: dict, tree: dict):
    """Class index -> genus / family index, plus the index -> name lists.

    Returns (species_to_genus, species_to_family, genus_names, family_names). Every class
    must be in the tree: a missing one would silently land in a shared unknown bucket."""
    missing = [idx_to_sp[i] for i in range(len(idx_to_sp)) if idx_to_sp[i] not in tree]
    if missing:
        raise ValueError(f"{len(missing)} classes have no taxonomy entry (e.g. {missing[:3]})")
    genus = [tree[idx_to_sp[i]]["genus"] for i in range(len(idx_to_sp))]
    family = [tree[idx_to_sp[i]]["family"] for i in range(len(idx_to_sp))]
    genus_names, family_names = sorted(set(genus)), sorted(set(family))
    g_idx = {g: i for i, g in enumerate(genus_names)}
    f_idx = {f: i for i, f in enumerate(family_names)}
    return [g_idx[g] for g in genus], [f_idx[f] for f in family], genus_names, family_names
