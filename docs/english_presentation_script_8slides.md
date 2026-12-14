# FogDet 10-Minute English Presentation Script & Coaching (8 Slides)

Matched 1:1 to `deliverables/final_submission/01_발표자료.pptx` (Target time: **9 min 00 sec – 9 min 30 sec**).

---

## Slide 1 — 1. Introduction (Target: 0:50)
- **한국어 핵심:** 냉동창고 안개 때문에 로봇 인지가 깨진다. 우리는 안개 제거(Defog) 전처리가 실제 검출·추적을 얼마나 올리는지 공정하게 검증하는 모듈형 파이프라인을 만들었다.
- **English Script:**
  > "Good afternoon, everyone. Today I will present our perception project, **FogDet**: a controlled evaluation of front-end dehazing for object detection and tracking in cold-storage warehouses.
  > In cold storage, condensation around doors creates dense fog that washes out image contrast and breaks robotic perception.
  > Instead of inventing a new black-box detector, we built a standardized modular pipeline — **Defog, YOLOv8n, Tracking, and Evaluation** — using 8,194 cold-storage RGB-D pairs.
  > Keeping the detector completely fixed, we systematically tested six dehazing conditions across two tracks: worker safety on Track A, and custom meat and icebox inventory on Track B — where we also expanded training data using both extra original warehouse frames and open-license web images."

---

## Slide 2 — 2. Problem Formulation (Target: 1:00)
- **한국어 핵심:** 안개 물리식 때문에 멀리 있는 물체가 하얗게 날아간다. 특히 흰 아이스박스는 흰 안개에 파묻혀 73%→14%로 망가지고, 기본 COCO 모델엔 고기·아이스박스가 아예 없다. 그래서 3가지 질문(RQ)을 세웠다.
- **English Script:**
  > "Physically, fog follows the atmospheric scattering model: $I(x) = J(x)t(x) + A(1 - t(x))$.
  > As distance increases, bright white airlight $A$ dominates the image and destroys local contrast.
  > As shown on the right, even a fine-tuned detector drops from 13 out of 13 meat packages in clear air down to just 5 in heavy fog. Worse yet, white styrofoam iceboxes blend into white fog, collapsing from 73% down to 14%.
  > Also, off-the-shelf COCO models have zero recall on warehouse meat and iceboxes.
  > This leads to three research questions: First, how much does dehazing actually boost detection? Second, how does it affect multi-object tracking and unseen domains? And third, does better visual quality always mean better detection?"

---

## Slide 3 — 3. Methodology (1/3): Pipeline & Scene-Disjoint Split (Target: 1:10)
- **한국어 핵심:** 4단계 구조다. 가장 중요한 건 **장면 단위 완전 분리(누수 0%)**와 **3회 반복(seed 42, 43, 44)** 검증이다.
- **English Script:**
  > "Here is our four-stage pipeline. Every dehazing module shares the exact same BGR image interface, followed by a fixed YOLOv8n detector at confidence 0.25, SORT and ByteTrack trackers, and quantitative evaluation.
  > To prevent data leakage between adjacent video frames, we strictly split the dataset at the **scene level**. Scenes 1, 2, 4, and 5 are used only for training, while Scenes 3, 6, and 10 are completely held out for testing.
  > Following the course guideline, every condition was repeated three times with seeds 42, 43, and 44. All raw per-seed JSON outputs and SHA-256 verification hashes are tracked in our repository's `results` folder."

---

## Slide 4 — 3. Methodology (2/3): Six Dehazing Conditions & DCP + CLAHE (Target: 1:15)
- **한국어 핵심:** 기본 4종(`identity`, `CLAHE`, `DCP`, `Learned`)에 더해, **교수님 피드백**을 반영해 `DCP+CLAHE` 직렬 조합을 정순(`DCP→CLAHE`)과 역순(`CLAHE→DCP`) 둘 다 실험했다.
- **English Script:**
  > "We evaluated four baseline conditions: raw `identity`, `CLAHE` local contrast, physics-based `DCP` with a Guided Filter to remove edge halos, and our lightweight `ResidualDehazeNet` trained on scene-disjoint pairs.
  > Following midterm feedback, we also implemented serial combinations of `DCP` and `CLAHE`.
  > Why combine them? Single `DCP` restores strong edges, but it severely over-darkens metallic doors and racks.
  > So we tested both orders: `DCP` followed by `CLAHE` to brighten dark shadows, and the reverse order, `CLAHE` followed by `DCP`, where the final Guided Filter suppresses noise amplified by `CLAHE`."

---

## Slide 5 — 3. Methodology (3/3): Two-Track Labeling Expansion & Auditing (Target: 1:10)
- **한국어 핵심:** 고기·아이스박스 라벨링 확장도 **두 방향**으로 검증했다. 방향 1은 원본 학습 씬 추가(302장), 방향 2는 공개 라이선스 웹 이미지 추가(341장). 특히 시각 검수로 빈 프레임과 무관한 웹 사진(곤충·건물 등)을 전량 걸러냈다.
- **English Script:**
  > "For Track B, we also verified two dataset-scaling strategies while keeping the 100-frame held-out test set completely untouched.
  > Starting from our 120-image baseline `v1`, Direction 1 adds 182 audited frames strictly from training scenes, reaching 302 training images. During visual auditing, we caught and removed 18 empty moving-rack frames that would have injected false negatives.
  > Direction 2 collects 160 open-license images from Wikimedia Commons with full license attribution. Visual contact-sheet auditing filtered out 121 irrelevant matches, leaving 39 clean meat and white styrofoam box images, for 341 total training images.
  > All three models were trained for 40 epochs under identical settings."

---

## Slide 6 — 4. Verification (1/3): Track A & Serial DCP + CLAHE Results (Target: 1:25)
- **한국어 핵심:** 표의 핵심 숫자 3개만 짚어라! ① `Learned`가 PSNR 1등이지만 Track A 검출은 물리 기반이 1등(PSNR ≠ mAP). ② `DCP→CLAHE`는 밝기 +55%, 흰 아이스박스 54.4% 1위. ③ 역순 `CLAHE→DCP`는 Track A 검출 23.1%, ByteTrack HOTA 57.7% 역대 1위.
- **English Script:**
  > "Now let's look at the quantitative verification across all six dehazing conditions.
  > First, notice a key scientific finding: `Learned` achieves the highest pixel quality at 21.3 dB PSNR, yet physics-based methods outperform it on the unseen Track A entry scene. Higher PSNR does not guarantee higher detector mAP.
  > Second, our serial `DCP` plus `CLAHE` combinations show a clear order effect.
  > Running `DCP` then `CLAHE` lifts average brightness by 55% and PSNR by 3.36 dB, achieving the #1 white icebox accuracy of 54.4% — nearly a 40-percentage-point jump over raw fog.
  > Reversing the order to `CLAHE` then `DCP` lets the final Guided Filter suppress background noise, setting all-time Track A records: 23.1% mAP@50 and 57.7% ByteTrack HOTA with only 4 false positives.
  > However, on clear fog-free frames, double contrast enhancement drops accuracy by over 10 percentage points."

---

## Slide 7 — 4. Verification (2/3): Two-Track Labeling Expansion Results (Target: 1:15)
- **한국어 핵심:** 방향 1(`v2_orig`)이 전 조건 1위(`DCP 50.3%`, 최초 50% 돌파!). 방향 2(웹 추가)는 고기(`meat`)에서는 역대 1위(`50.3%`)를 찍었지만 아이스박스는 모양이 달라 소폭 하락했다. → 클래스별 선별 적용이 답!
- **English Script:**
  > "Slide 7 compares our three 40-epoch Track B models on the exact same held-out test scenes.
  > In-domain expansion, `v2_orig` in blue, improves every single dehazing condition. It lifts raw-fog detection by nearly 10 percentage points and pushes `DCP` to 50.3% — our first Track B model to break 50%, with 56.1% on white iceboxes. It also largely eliminates clear-frame degradation.
  > Adding curated web images, shown in green, reveals an interesting class-specific effect. For texture-rich `meat`, web images boost accuracy across all four conditions, peaking at 50.3% under `Learned` — our best meat score overall.
  > In contrast, `icebox` drops slightly due to shape differences between web food containers and large warehouse coolers. Therefore, in-domain expansion should be the primary strategy, with web data applied selectively to `meat`."

---

## Slide 8 — 4. Verification (3/3): 4-Way Result Videos & Deployment Conclusion (Target: 1:10)
- **한국어 핵심:** 4분할 영상 2개를 실제로 틀면서 보여주고, 마지막 결론 한 마디(**안개 감지 적응형 게이팅**)로 깔끔하게 마무리!
- **English Script:**
  > "Finally, here are two real-time 4-way comparison videos comparing Identity, CLAHE, DCP, and `DCP -> CLAHE` side by side.
  > On the left, in Scene S07, raw fog misses the worker completely, while `DCP` and `DCP -> CLAHE` recover stable detection and ByteTrack trajectories.
  > On the right, on held-out meat and white icebox racks, `DCP -> CLAHE` keeps the rack bright and clear while recovering the hidden white boxes.
  > To conclude, our experiments show that dehazing provides massive gains in heavy fog, but hurts accuracy and speed in clear air. Therefore, a practical cold-storage robot should use **fog-aware adaptive gating**: bypass preprocessing at 150 to 200 FPS in clear air, and trigger `CLAHE -> DCP` for safety tracking or `DCP -> CLAHE` / `Learned` for inventory only when dense fog is detected.
  > Thank you for listening. I am happy to answer any questions."

---

## Q&A 예상 질문 Top 5 & 2문장 영어 방어 답변

1. **Q: Why did you use `ResidualDehazeNet` instead of `AOD-Net`?**
   - **A:** "Both `AOD-Net` (1.7K params) and `ResidualDehazeNet` (~85K params) are implemented in `fogdet/defog.py`. In our head-to-head 20-epoch comparison on the exact same split (`results/aodnet_vs_resdehaze.json`), `ResidualDehazeNet` beat `AOD-Net` across every metric — +1.35 dB higher validation PSNR (21.46 vs. 20.11 dB), +6.6 pp higher Track B v1 mAP (48.3% vs. 41.7%), and +2.4 pp higher v2 mAP (49.3% vs. 46.9%) — so we selected it as our main learned dehazer."
2. **Q: Why is the standard deviation `0.00` for mAP across your 3 repeats?**
   - **A:** "Because YOLOv8n inference with fixed weights on deterministic image inputs produces identical bounding boxes across seeds 42, 43, and 44 — which we verified via matching SHA-256 hashes in `results/repeat_evidence_per_seed.json`. Meanwhile, runtime latency varies across runs, so we also report FPS mean and standard deviation."
3. **Q: Why did `DCP` beat `Learned` on Track A even though `Learned` had much higher PSNR?**
   - **A:** "`Learned` was trained only on warehouse shelf scenes, so the warehouse entry door in Track A was an unseen domain. Physics-based `DCP` does not overfit to training scenes and creates strong edge contrast that helps YOLO, even when overall brightness is darker."
4. **Q: Why did adding web images help `meat` but slightly hurt `icebox`?**
   - **A:** "Packaged meat benefits from texture and color diversity in web photos, boosting `meat` AP to 50.3%. However, web styrofoam images include small takeout containers that differ in shape and scale from large cold-storage coolers, causing a slight domain shift."
5. **Q: `DCP` runs at ~9 FPS. Isn't that too slow for a real robot?**
   - **A:** "That is exactly why we recommend **fog-aware adaptive gating**: in clear air the robot bypasses dehazing and runs at 150–200 FPS. Under heavy fog, estimating the dark channel at half resolution or using `ResidualDehazeNet` (~17 FPS) easily meets real-time warehouse robot speeds."
