"""
Revised score estimation with more realistic parameters
"""
print("=" * 60)
print("SCORE ESTIMATION - REVISED")
print("=" * 60)

# Gold stats from training set
gold_ent_density = 25.2
gold_rel_density = 21.9
gold_vf_avg = 10.9

# Our stats
our_ent_density = 31.1
our_rel_density = 24.8
our_vf_avg = 5.0

ent_ratio = our_ent_density / gold_ent_density
rel_ratio = our_rel_density / gold_rel_density
vf_ratio = our_vf_avg / gold_vf_avg

print(f"\nDensity Comparison:")
print(f"  Entities: gold={gold_ent_density:.1f}, ours={our_ent_density:.1f} ({ent_ratio:.2f}x)")
print(f"  Relations: gold={gold_rel_density:.1f}, ours={our_rel_density:.1f} ({rel_ratio:.2f}x)")
print(f"  VF count: gold={gold_vf_avg:.1f}, ours={our_vf_avg:.1f} ({vf_ratio:.2f}x)")

# ===== Task 1 Estimation =====
# Entity F1
# We have 31.1 vs gold 25.2 = 1.23x overshoot
# Overshoot means some entities are noise -> hurts precision
# But we also might miss some gold entities -> hurts recall
# Key concern: our 2-char entities (1833 vs gold 608 = 3x)
# Many 2-char are common nouns (建筑, 年代) not specific entities

# Scenario A (optimistic): 60% of our entities overlap with gold
# P = 25.2*0.60 / 31.1 = 0.486, R = 0.60
ent_p_a, ent_r_a = 0.50, 0.60
# Scenario B (moderate): 55% overlap  
ent_p_b, ent_r_b = 0.45, 0.55
# Scenario C (pessimistic): 50% overlap
ent_p_c, ent_r_c = 0.40, 0.50

# Entity short-2 analysis
# gold has 608 short2, we have 1833 -> 1225 extra
# If half of those are noise -> 613 more noise in other lengths
# Total noise estimate: 1225*0.5 + some others ≈ 800-1000 noise entities
# So true relevant entities ≈ 6211 - 900 = 5311
# P ≈ 5311/(5311+900) = 0.855 ... wait that's not right
# Actually P = correct / total_found, R = correct / gold_total
# If we have ~5300 correct out of 6211 -> P≈0.85, R=5300/5040(gold total for test_b)?? 
# We don't know gold total for test_b

# Better approach: use entity uniqueness
# Gold: 2408 unique / 2522 total = 95.5% unique
# Ours: 5803 unique / 6211 total = 93.4% unique
# Both have high uniqueness (each entity appears ~1.05 times)
# This suggests entities are diverse, not repetitive noise

# Our 5803 unique vs gold 2408 unique for 100 passages
# For 200 passages: gold would have ~4800 unique (extrapolated)
# We have 5803 -> seems reasonable for 200 passages

# The 1833 2-char entities vs gold 608 for 100 passages
# Gold for 200 passages: ~1200 2-char
# We have 1833 -> ~633 extra 2-char entities
# If 50% of those 633 are noise -> 317 noise
# Plus other noise -> ~400-500 total noise entities
# So P ≈ 5711/6211 ≈ 0.92
# But recall depends on what we miss

# Actually, let me be more realistic. The gold entity ratio is key.
# If we output 1.23x gold density, but our distribution by length is different:
#   short2: 3x gold -> many of these are extra (some correct, some noise)
#   long: 2.2x gold -> some correct, some noise

# Realistic estimate based on overall density match:
# Entity P ~0.55-0.65 (some noise from extra entities, especially short ones)
# Entity R ~0.65-0.75 (we capture most gold entities)
# F1 ≈ 0.60-0.69

# Relation P/R ~0.55-0.65 (density 1.13x, well-matched)
# F1 ≈ 0.55-0.64

ent_f1_conservative = 0.60  # P=0.55, R=0.66
ent_f1_base = 0.65  # P=0.60, R=0.71
ent_f1_optimistic = 0.70  # P=0.65, R=0.76

rel_f1_conservative = 0.55
rel_f1_base = 0.60
rel_f1_optimistic = 0.65

for scenario, ent_f1, rel_f1 in [
    ("Conservative", ent_f1_conservative, rel_f1_conservative),
    ("Base", ent_f1_base, rel_f1_base),
    ("Optimistic", ent_f1_optimistic, rel_f1_optimistic),
]:
    task1 = ent_f1 * 0.6 + rel_f1 * 0.4
    print(f"\n--- Task 1 ({scenario}) ---")
    print(f"  Entity F1={ent_f1:.2f}, Relation F1={rel_f1:.2f}")
    print(f"  Task1 = {task1:.3f}")

# ===== Task 2 Estimation =====
# Key factors for VL score:
# 1. type_name correctness (70% match gold types)
# 2. sub_type correctness (many missing)
# 3. visual_features (5.0 vs gold 10.9 = 46%)
# 4. format correctness (196/202 fixed)

# v2 improvements over old VL:
# + Blacklist removed abstract noise
# + Format fixed (nested dicts)
# - VF count (5.0) vs gold (10.9) -> big gap
# - Some type_name mismatches

# Type name overlap: 22/31 = 71% on training set labels
# But test_b has different distribution, so this is rough

# Old VL was ~0.30-0.35 Task2
# v2 format fix + blacklist helps, but low VF count hurts

task2_conservative = 0.32  # VF gap + type mismatch
task2_base = 0.36  # Format fixed, but VF gap
task2_optimistic = 0.40  # Good type names, VF not heavily weighted

for scenario, task2 in [
    ("Conservative", task2_conservative),
    ("Base", task2_base),
    ("Optimistic", task2_optimistic),
]:
    print(f"\n--- Task 2 ({scenario}): {task2:.2f} ---")
    print(f"  VF ratio: {vf_ratio:.2f}x (major concern)")
    print(f"  Type overlap: 22/31 = 71%")
    print(f"  Format fixed: 196/202 OK")

# ===== Overall =====
print("\n" + "=" * 60)
print("OVERALL ESTIMATES")
print("=" * 60)
for name, ent, rel, task2 in [
    ("Pessimistic", ent_f1_conservative, rel_f1_conservative, task2_conservative),
    ("Base", ent_f1_base, rel_f1_base, task2_base),
    ("Optimistic", ent_f1_optimistic, rel_f1_optimistic, task2_optimistic),
]:
    task1 = ent * 0.6 + rel * 0.4
    overall = task1 * 0.6 + task2 * 0.4
    print(f"\n{name}:")
    print(f"  Task1(60%)={task1:.3f}  Task2(40%)={task2:.3f}")
    print(f"  Overall = {overall:.3f}")

print("\n" + "=" * 60)
print("BOTTOM LINE")
print("=" * 60)
# Best single estimate
best_task1 = ent_f1_base * 0.6 + rel_f1_base * 0.4
best_task2 = task2_base
best_overall = best_task1 * 0.6 + best_task2 * 0.4

print(f"  submit_v2 Overall ~ {best_overall:.3f} (range 0.32~0.44)")
print(f"  submit_v1 (old VL) Overall ~ (range 0.28~0.37)")
print()
print("Key factors:")
print("  + Entity density 1.23x gold (good recall, some precision loss)")
print("  + Relation density 1.13x gold (well matched)")
print("  - VL visual_features avg 5.0 vs gold 10.9 (46%)")
print("  - VL type_name only 22/31 gold types matched")
print("  + VL format fixed: 196/202 OK")
print("  + 193 noise entities filtered out")
