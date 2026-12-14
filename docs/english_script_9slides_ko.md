# FogDet 최종 발표 영어 대본 (9장, 약 9분)

기준 파일: `deliverables/final_submission/01_발표자료.pptx` (2026-12-14 최종본)
말하는 속도: 분당 약 130단어. 슬라이드별 목표 시간을 합치면 약 8분 50초예요.

**표기법:**
- `/`: 문장 안에서 짧게 쉬기 (반 박자)
- `//`: 문장 끝에서 길게 쉬기 (한 박자)
- **굵게**: 힘주어 강조할 단어
- `[ ]`: 동작 지시

**숫자 읽는 법**
- `mAP@50` = "m-A-P at fifty"
- `pp` = "percentage points"
- `HOTA` = "HO-ta"
- `CLAHE` = "CLAH-hee"
- `DCP` = "D-C-P"
- `DCP→CLAHE` = "DCP then CLAHE"
- `23.1%` = "twenty-three point one percent"
- `8,194` = "eight thousand one hundred ninety-four"
- `~9 FPS` = "about nine frames per second"

| # | 슬라이드 | 목표 시간 | 누적 |
|---|---|---|---|
| 1 | Cover | 0:15 | 0:15 |
| 2 | Motivation and Controlled Evaluation Scope | 1:00 | 1:15 |
| 3 | Fog Physics, White-Object Collapse, and Research Questions | 1:05 | 2:20 |
| 4 | Modular Pipeline Architecture and Scene-Disjoint Data Split | 1:00 | 3:20 |
| 5 | Dehazing Front-Ends and Serial DCP + CLAHE Order Design | 0:50 | 4:10 |
| 6 | Track B Dataset Expansion: In-Domain vs. Web Images | 1:05 | 5:15 |
| 7 | Six-Condition Results: Order Effects and Failure Modes | 1:15 | 6:30 |
| 8 | Track B Scaling: In-Domain Frames vs. Web Images | 0:55 | 7:25 |
| 9 | 4-Way Video Verification and Deployment Strategy | 1:25 | 8:50 |

---

## Slide 1 · Cover (0:15)

> Good afternoon. // We are **Perception Team 1**. //
> Our project is **FogDet**: / a controlled evaluation of front-end dehazing / for cold-storage robot perception. //

안녕하세요. 저희는 Perception 1팀입니다.
저희 프로젝트는 FogDet으로, 냉동창고 로봇 인식을 위한 전처리 안개 제거를 통제된 조건에서 평가한 연구입니다.

---

## Slide 2 · Motivation and Controlled Evaluation Scope (1:00)

> In a cold-storage warehouse, / fog forms **when the door opens**. //
> Look at this frame. // With raw fog, / the detector finds **zero** workers. //
> After dehazing, / the same detector **finds him**. //

냉동창고에서는 문이 열릴 때 안개가 생깁니다.
이 프레임을 보세요. 안개 낀 원본에서는 검출기가 작업자를 한 명도 찾지 못합니다.
안개를 제거하면 같은 검출기가 작업자를 찾습니다.

> So our goal is simple. //
> We **fix** one detector, / YOLOv8n, / and swap **only** the dehazing step. //
> We test **six** methods / and measure mAP, / HOTA, / and FPS. //

그래서 목표는 간단합니다.
검출기 하나(YOLOv8n)를 고정하고 안개 제거 단계만 바꿉니다.
여섯 가지 방법을 시험하고 mAP, HOTA, FPS를 측정합니다.

> We use **eight thousand one hundred ninety-four** RGB-D frames / from seven scenes. //
> Track A is **safety**: / tracking a worker in scene S07. //
> Track B is **cargo**: / meat and white iceboxes / in S03 and S06. //
> Everything runs on an RTX 4060, / with three seeds / and eleven passing tests. //

일곱 개 장면에서 찍은 8,194장의 RGB-D 프레임을 사용합니다.
Track A는 안전 트랙으로, S07 장면에서 작업자를 추적합니다.
Track B는 화물 트랙으로, S03과 S06의 고기와 흰 아이스박스를 다룹니다.
모든 실험은 RTX 4060에서 시드 3개로 돌렸고, 테스트 11개를 모두 통과했습니다.

> **First** the problem, / **then** our method, / **then** three findings. //

먼저 문제를, 다음으로 저희 방법을, 마지막으로 세 가지 발견을 말씀드리겠습니다.

---

## Slide 3 · Fog Physics, White-Object Collapse, and Research Questions (1:05)

> Fog follows the **scattering model** on the right. //
> The camera sees the real scene, / J, / mixed with bright airlight, / A. //
> The thicker the fog, / the **more airlight** we see. //

안개는 오른쪽의 산란 모델을 따릅니다.
카메라는 실제 장면 J에 밝은 대기광 A가 섞인 영상을 봅니다.
안개가 짙을수록 대기광이 더 많이 보입니다.

> On the left, / our fine-tuned meat detector finds **thirteen out of thirteen** in clear air. //
> In heavy fog, / it finds **only five**. //

왼쪽을 보면, 저희가 파인튜닝한 고기 검출기는 맑을 때 13개 중 13개를 모두 찾습니다.
짙은 안개에서는 5개만 찾습니다.

> **Three** things fail. //
> First, / white iceboxes **blend into** white fog. / AP at fifty falls from **seventy-three** / to **fourteen** percent. //
> Second, / a COCO-pretrained model scores **zero** on meat and iceboxes. //
> Third, / about **half** of the depth pixels are missing. //

세 가지가 무너집니다.
첫째, 흰 아이스박스가 흰 안개에 묻힙니다. AP@50이 73%에서 14%로 떨어집니다.
둘째, COCO로 사전학습한 모델은 고기와 아이스박스에서 0%입니다.
셋째, 깊이 픽셀의 약 절반이 비어 있습니다.

> This gives three research questions. //
> One: / does dehazing **raise mAP**? //
> Two: / does tracking **survive** the domain shift? //
> Three: / does better image quality, / PSNR, / mean better detection? / And what does it **cost** in clear air? //

그래서 연구 질문이 세 가지입니다.
첫째, 안개 제거가 mAP를 올리는가?
둘째, 도메인이 바뀌어도 추적이 유지되는가?
셋째, 화질 지표인 PSNR이 좋으면 검출도 좋은가? 맑은 날에는 어떤 손해가 있는가?

---

## Slide 4 · Modular Pipeline Architecture and Scene-Disjoint Data Split (1:00)

> Our pipeline has **four** stages. //
> RGB-D input, / a swappable defog module, / a **fixed** YOLOv8n with tracking, / and evaluation over three seeds. //
> Every defog method uses the same image format, / so **only** the defog step changes. //

파이프라인은 네 단계입니다.
RGB-D 입력, 교체 가능한 안개 제거 모듈, 추적을 붙인 고정 YOLOv8n, 그리고 시드 3개 반복 평가입니다.
모든 안개 제거 방법이 같은 이미지 형식을 쓰기 때문에 바뀌는 것은 안개 제거 단계뿐입니다.

> The table shows our split. //
> We split **by scene**, / not by frame. //
> Four scenes are for training only. //
> The three **blue** scenes / are held out for testing. //
> So no neighboring frame leaks into the test set. / Leakage is **zero** percent. //

표는 데이터 분할입니다.
프레임 단위가 아니라 장면 단위로 나눴습니다.
네 장면은 학습에만 씁니다.
파란색 세 장면은 시험용으로 따로 뗐습니다.
그래서 인접 프레임이 시험 세트로 새지 않습니다. 누수는 0%입니다.

---

## Slide 5 · Dehazing Front-Ends and Serial DCP + CLAHE Order Design (0:50)

> We compare **four** baseline methods. / The speeds are on the slide. //
> Identity is raw fog, / and the **fastest**. //
> CLAHE boosts local contrast. //
> DCP uses a physics prior, / but runs at only **about nine** FPS. //
> And ResidualDehazeNet is our **small learned** model. //

기본 방법 네 가지를 비교합니다. 속도는 슬라이드에 있습니다.
Identity는 안개 낀 원본 그대로이고 가장 빠릅니다.
CLAHE는 국소 대비를 높입니다.
DCP는 물리 사전지식을 쓰지만 초당 약 9프레임밖에 안 됩니다.
ResidualDehazeNet은 저희가 만든 작은 학습 모델입니다.

> At the midterm, / we got feedback to **combine** DCP and CLAHE. //
> So we tested **both orders**. //
> DCP then CLAHE / **brightens** dark shadows. //
> CLAHE then DCP / puts the filter last, / so it is **less noisy**. //

중간발표 때 DCP와 CLAHE를 결합해 보라는 피드백을 받았습니다.
그래서 두 순서를 모두 시험했습니다.
DCP→CLAHE는 어두운 그림자를 밝게 끌어올립니다.
CLAHE→DCP는 필터가 마지막에 와서 노이즈가 적습니다.

---

## Slide 6 · Track B Dataset Expansion: In-Domain vs. Web Images (1:05)

> For Track B, / we asked: / **what data** helps most? //
> We compare three training sets, / named by size. //
> The baseline has **one hundred twenty** images. //
> Adding our own frames / gives **three hundred two**. //
> Adding web images / gives **three hundred forty-one**. //

Track B에서는 어떤 데이터가 가장 도움이 되는지 물었습니다.
학습 세트 세 개를 장수로 부르겠습니다.
기준 세트는 120장입니다.
여기에 저희 프레임을 더하면 302장입니다.
여기에 웹 이미지를 더하면 341장입니다.

> Why web images? / One hundred twenty images **lack variety**, / so we tested whether open photos help. //
> All three use the **same** training / and the **same** one hundred test frames. //

웹 이미지를 쓴 이유는, 120장으로는 종류가 부족해서 공개 웹 사진이 도움이 되는지 확인하기 위해서입니다.
세 가지 모두 학습 조건과 시험 프레임 100장이 같습니다.

> On the right / is our visual audit. //
> We removed **eighteen** empty frames. //
> And we purged **one hundred twenty-one** off-topic web photos. / Only thirty-nine were kept. //

오른쪽은 눈으로 직접 한 데이터 점검입니다.
빈 프레임 18장을 뺐습니다.
그리고 주제와 맞지 않는 웹 사진 121장을 걸러 냈습니다. 39장만 남겼습니다.

---

## Slide 7 · Six-Condition Results: Order Effects and Failure Modes (1:15)

> This is our **main result**, / in heavy fog. //
> **Blue bold** / marks the best in each column. //

저희의 핵심 결과이고, 짙은 안개 조건입니다.
파란 굵은 글씨가 각 열의 1등입니다.

> Look at this row. // **CLAHE then DCP** / wins all four tracking columns. //
> Track A mAP / rises to **twenty-three point one** percent, / and HOTA reaches **fifty-seven point seven**. //

이 행을 보세요. CLAHE→DCP가 추적 관련 네 열에서 모두 1등입니다.
Track A mAP는 23.1%까지 오르고, HOTA는 57.7%입니다.

> The **order matters**. //
> DCP then CLAHE / is best on iceboxes, / at **fifty-four point four**. / But it is **noisier**. //

순서가 중요합니다.
DCP→CLAHE는 아이스박스에서 54.4%로 1등이지만, 노이즈가 더 많습니다.

> Now the failures. //
> PSNR does **not** predict mAP. //
> The learned model has the best PSNR, / but its tracking **collapses** / to nine point one percent MOTA. //
> And in clear air, / dehazing **always** / costs about ten points. //

이제 실패한 부분입니다.
PSNR로 mAP를 예측할 수 없습니다.
학습 모델은 PSNR이 가장 높지만, 추적 MOTA는 9.1%로 무너집니다.
그리고 맑은 날에도 항상 안개 제거를 켜 두면 약 10점 손해입니다.

> One honest limit: / our test set is **small**, / so we read gaps of one or two points / as **trends**. //
> Also, / the worker track has **no human labels**. / We used a larger model, / YOLOv8m, / as the answer key. / The meat and icebox labels / were **checked by hand**. //

한계도 솔직히 말씀드리겠습니다. 시험 세트가 작아서 1~2점 차이는 경향으로만 봅니다.
또 작업자 트랙에는 사람이 만든 정답이 없어서, 더 큰 YOLOv8m 모델의 결과를 임시 정답으로 썼습니다. 고기와 아이스박스 정답은 사람이 직접 검수했습니다.

---

## Slide 8 · Track B Scaling: In-Domain Frames vs. Web Images (0:55)

> Now, / which data helped? //
> The **blue** bars / are the three hundred two-image set, / with our own frames added. //
> They improve **all four** conditions. / DCP reaches **fifty point three** percent. //
> They also **remove** the clear-air drop. //

그럼 어떤 데이터가 도움이 됐을까요?
파란 막대는 저희 프레임을 더한 302장 세트입니다.
네 조건 모두에서 올랐습니다. DCP는 50.3%까지 올랐습니다.
맑은 날의 성능 하락도 없앴습니다.

> The **green** bars / are the three hundred forty-one-image set, / with web images added. //
> Meat goes **up**. //
> But iceboxes **drop**, / because web iceboxes look different. //
> So we use web data / for **meat only**. //

초록 막대는 웹 이미지까지 더한 341장 세트입니다.
고기는 올랐습니다.
하지만 웹의 아이스박스는 모양이 달라서 아이스박스 점수는 내려갔습니다.
그래서 웹 데이터는 고기에만 씁니다.

---

## Slide 9 · 4-Way Video Verification and Deployment Strategy (1:25)

> Let me show two videos. //
> Each has four panels: / raw fog, / CLAHE, / DCP, / and DCP then CLAHE. //

영상 두 개를 보여 드리겠습니다.
각 영상은 네 칸으로, 원본 안개, CLAHE, DCP, DCP→CLAHE입니다.

**[영상 1 클릭, 약 11초]**

> Video one / is the worker in S07. / Watch the **top row**. //
> As the fog thickens, / raw fog **loses him** first, / then CLAHE. //
> But both DCP panels / **keep tracking** him. //

영상 1은 S07의 작업자입니다. 윗줄을 보세요.
안개가 짙어지면 원본이 먼저 작업자를 놓치고, 다음으로 CLAHE가 놓칩니다.
하지만 DCP 두 칸은 계속 추적합니다.

**[영상 2 클릭, 약 17초. 아이스박스 장면이 나오면 말하기 시작]**

> Video two is cargo. / First meat, / then white iceboxes. //
> Raw fog finds **only one** icebox. / DCP then CLAHE / usually finds **five to seven**. //

영상 2는 화물입니다. 먼저 고기, 다음으로 흰 아이스박스가 나옵니다.
원본은 아이스박스를 1개만 찾습니다. DCP→CLAHE는 보통 5~7개를 찾습니다.

> So here is our deployment strategy. //
> In **clear air**, / skip dehazing / and run at full speed. //
> In **heavy fog**, / use CLAHE then DCP for **worker safety**, / or DCP then CLAHE for **cargo**. //
> DCP is slow, / so we **turn it on** only when fog is detected. //

그래서 배치 전략은 이렇습니다.
맑을 때는 안개 제거를 건너뛰고 최고 속도로 돌립니다.
짙은 안개에서는 작업자 안전에는 CLAHE→DCP를, 화물에는 DCP→CLAHE를 씁니다.
DCP는 느리기 때문에 안개가 감지될 때만 켭니다.

**[잠시 멈춤 1초. 청중을 보고, 다음 문장은 천천히 또박또박]**

> In short: // dehazing **helps** in fog, // the **order** matters, // and **in-domain data** / matters most. //
> Thank you. / We are happy to take questions. //

정리하면, 안개 속에서는 안개 제거가 도움이 되고, 결합 순서가 중요하며, 같은 환경의 데이터가 가장 중요합니다.
감사합니다. 질문 받겠습니다.

---

### 발표 팁
- 5번과 7번은 숫자를 다 읽지 말고 대본에 있는 숫자만 말하세요. 나머지는 슬라이드가 보여 줘요.
- 7번 "Look at this row."를 말할 때 CLAHE → DCP 행을 손이나 포인터로 가리키세요.
- 9번 영상 1은 11초로 짧아요. 클릭하자마자 "Watch the top row."라고 말하세요.
- 7번의 한계 두 문장은 예상 질문(데이터가 작다, 참조 라벨이다)을 미리 막아 주니 꼭 남겨 두세요.
