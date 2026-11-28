# Factorial designs

Most experiments vary more than one thing at once. Rather than inventing composite
treatment names like `Paired_Chrim` and unpicking them later, declare the factors and let
pyFLIC keep them separate.

## Declaring factors

```yaml
global:
  experimental_design_factors:
    paired: [Paired, Unpaired]
    genotype: [Chrim, WCS]
```

Each key is a factor name; its value is the list of levels that factor can take.

An [Experiment Type](concepts-experiment-types.md#building-your-own-type) may name factors
of its own, such as `Genotype`. Every config of that type must declare them, with the
levels of its own study, and may add more. A type with a **Treatment control** also needs
`control_level:`, one of the levels of its control factor — see
[Control comparisons](concepts-experiment-types.md#control-comparisons).

## Assigning chambers

Once factors are declared, chamber assignments become **comma-separated levels, in the
same order the factors are listed**:

```yaml
dfms:
  1:
    chambers:
      1: Paired,Chrim
      2: Unpaired,Chrim
      3: Paired,WCS
      4: Unpaired,WCS
```

Chamber 1 is tagged `paired=Paired` and `genotype=Chrim`.

The order is positional, not by name. With the declaration above, `Chrim,Paired` is not a
clever reordering — it is an error, because `Chrim` is not a level of `paired`. If you
reorder the factor declarations later, every chamber assignment in the file must be
reordered to match. Run `pyflic lint` after any such edit.

## Why bother

Two things become possible that composite names cannot give you.

**Statistics on each factor separately.** With factors declared, pyFLIC can fit models with
main effects and interactions — the effect of pairing, the effect of genotype, and whether
pairing acts differently in the two genotypes. A single fused treatment label collapses all
of that into one categorical variable and the interaction becomes unaskable.

**Plots faceted by factor.** Figures can be split by one factor and coloured by another,
which is the normal way to present a two-factor design.

## Keeping it consistent

- Every chamber must specify a level for **every** declared factor. Partial assignments
  are not allowed — there is no "not applicable" level unless you declare one.
- Levels are matched exactly, so `WCS` and `wcs` are different levels and one of them is
  almost certainly a typo.
- Adding a factor means editing every chamber assignment in the file. Decide your design
  before you write the configuration, or use the [Config Editor](app-config-editor.md):
  its chamber table has one column per factor, each a dropdown of that factor's levels, and
  it writes the comma-separated assignments in the right order.

## Progressive Ratio: roles are not factors

In a Progressive Ratio experiment, paired and yoked are **roles**, named by
`paired_chambers:` or read from `Program.txt`'s linkage, not treatment levels — both
chambers of a pair carry the same treatment, and the analysis compares them within the
group. Declaring a `paired` factor would give the two chambers different treatments, which
the type refuses. Use factors for what varies *between* chamber groups, such as genotype
or dose. A design of single chambers, with no yoked controls, has only paired chambers:
there is nothing to declare either. See
[Progressive Ratio experiments](concepts-progressive-ratio.md#chamber-groups-paired-and-yoked).
The same holds for the Roles of any optogenetic DFM — see
[Roles are read, not written](config-dfms-chambers.md#roles-are-read-not-written).

## Without factors

If you declare no factors, chamber assignments are plain treatment names:

```yaml
chambers:
  1: Sucrose
  2: Water
```

This is right for a one-factor experiment. Reach for factors when you genuinely cross two
or more variables — not to avoid typing a longer name.

---

Related: [DFMs, chambers and exclusions](config-dfms-chambers.md) ·
[Configuration file structure](config-structure.md)
