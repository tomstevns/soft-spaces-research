# Soft Spaces II — Theory ledger v0.2

Dato: 1. oktober 2026  
Grundlag: Whitepaper v0.2  
Etape: G0 — matematisk grundlag  
Status: Første arbejdsudkast; ingen nye empiriske resultater eller nytteclaims.

Dette dokument skal gemmes i:
`SoftSpaces_II_Geometric_Extensions/V_1_0/docs/theory_ledger/`.

## 1. Formål og videnskabelig grænse

Vi vil beskrive, hvordan en familie af påvirkninger af et kvantesystem giver
en familie af operatorresponser, og hvordan disse responser forstærker eller
modarbejder hinanden. Først definerer vi konstruktionen; derefter vælger vi
dens sammenfattende mål.

Phase 1–7 forbliver afsluttet historisk evidens. Ingen definition, tærskel,
resultatfil eller konklusion fra disse faser ændres af dette dokument.
En ny responsoperator må ikke stiltiende identificeres med de historiske
bidrag A_m. Den forbindelse skal dokumenteres særskilt.

Vi skelner mellem:

- **Definition:** et valg af matematisk objekt.
- **Bevist resultat:** noget, som følger af udtrykkelige forudsætninger.
- **Kandidat:** et muligt valg, som endnu ikke er fastlagt som programmets respons.
- **Åbent spørgsmål:** en forbindelse eller egenskab, som endnu ikke er etableret.

## 2. Arkitekturen — hvad indgår?

Vi skriver arkitekturen som

\[
\mathfrak A=(\mathcal H,H,P,\Omega,\mu,\Delta H(\lambda),A(\lambda)).
\]

| Symbol | Matematisk betydning | Forklaring |
|---|---|---|
| \(\mathcal H\) | Endeligdimensionalt Hilbert-rum | Rummet for systemets tilstande |
| \(H\) | Hermitisk Hamiltonian | Operatoren, der beskriver energier og koblinger |
| \(P\) | Ortogonal spektralprojektor | Udpeger de energitilstande, som udgør vores mål-underrum |
| \(\Omega\) | Perturbations- eller kontrolrum | De påvirkninger, vi tillader |
| \(\mu\) | Endeligt, positivt mål på \(\Omega\) | Angiver vægt eller sandsynlighed for påvirkningerne |
| \(\Delta H(\lambda)\) | Hermitisk perturbation | Den konkrete påvirkning ved parameteren \(\lambda\) |
| \(A(\lambda)\) | Operatorrespons | Den virkning, vi vælger at beskrive |

En projektor opfylder \(P^2=P=P^\dagger\). At anvende den to gange giver
samme resultat som én gang. Den beholder komponenten i mål-underrummet.

Vi kræver indledningsvis, at målgruppen af energier er adskilt fra resten
af spektret ved et positivt gab. Energier inden for målgruppen må gerne
være degenererede. Projektorens rang holdes fast under tilstrækkeligt små
perturbationer.

**Åbent valg G0-A:** Responsen \(A(\lambda)\) er endnu ikke fastlagt.
Det er ikke nok at kende påvirkningen; vi skal også vælge, hvilken virkning
af påvirkningen operatoren repræsenterer.

## 3. Kandidat: projektorens førsteordensrespons

For hver påvirkning V = ΔH(λ) betragter vi

\[
H_\varepsilon=H+\varepsilon V.
\]

Her er ε en lille, dimensionsløs styrkeparameter; V har samme enhed som H.
Lad Pε være spektralprojektoren for den fortsatte, isolerede målgruppe.
En naturlig **kandidat** er

\[
B(V)=\left.\frac{dP_\varepsilon}{d\varepsilon}\right|_{\varepsilon=0},
\qquad A(\lambda)=B(\Delta H(\lambda)).
\]

På gymnasieniveau: En afledt fortæller, hvor hurtigt noget ændrer sig.
B(V) fortæller, hvordan projektoren begynder at ændre sig, når vi skruer
lidt op for påvirkningen. Den beskriver bevægelse af underrummet, ikke
blot ændringen af energierne.

Dette er en præcis kandidat til sammenligning med standard projektorgeometri.
Det er **ikke** et bevis for, at vi har rekonstrueret den oprindelige
Soft-Space-respons.

### 3.1 Udledning af de relevante matrixelementer

Differentiering af Pε² = Pε giver

\[
PB+BP=B.
\]

Med Q = I − P følger PBP = 0 og QBQ = 0: B indeholder kun forbindelser
mellem mål-underrummet og dets komplement.

Differentiering af [Hε,Pε] = 0 giver

\[
[H,B]+[V,P]=0.
\]

I en energibasis, med a i målgruppen og q udenfor, bliver det

\[
(E_q-E_a)B_{qa}+V_{qa}=0,
\qquad B_{qa}=\frac{V_{qa}}{E_a-E_q}.
\]

Da B er Hermitisk, er B_aq det komplekskonjugerede af B_qa.
Disse ligninger bestemmer førsteordensresponsen entydigt, når der er et gab
mellem de to grupper.

Forklaring: En kobling mellem to energitilstande flytter underrummet.
Et stort energigab dæmper bevægelsen; et lille gab gør bevægelsen større.
Et lille gab begrænser også det område, hvor førsteordensbeskrivelsen er god.

## 4. Sammenfatning af en operatorfamilie

Frobeniusnormen er en matrix' størrelse:

\[
\|X\|_F=\sqrt{\operatorname{Tr}(X^\dagger X)}.
\]

Den svarer til at tage kvadratroden af summen af de absolutte kvadrater
af alle matrixelementerne. Den fungerer som længden af en pil, men for
en matrix.

For en målelig familie A, hvor ∫||A||F dμ er endelig, definerer vi

\[
S_\mu=\int_\Omega A(\lambda)\,d\mu(\lambda),\quad
M_\mu=\|S_\mu\|_F,\quad
T_\mu=\int_\Omega\|A(\lambda)\|_F\,d\mu(\lambda).
\]

Når Tμ > 0, definerer vi også

\[
C_\mu=M_\mu/T_\mu.
\]

Sμ er den samlede responsoperator. Mμ er dens størrelse. Tμ er den
samlede aktivitet før udligning. Cμ beskriver organisering relativt til
aktiviteten. Vi gemmer alle fire; forholdstallet erstatter ikke familien.

### 4.1 Eksistens og grænser — bevist

I endelig dimension sikrer målelighed og integrabel norm, at integralet
findes; det kan beregnes elementvis. Trekantsuligheden giver

\[
0\le M_\mu\le T_\mu,\qquad 0\le C_\mu\le1.
\]

Når Tμ = 0, er A = 0 næsten overalt. Sμ og Mμ er da nul, men Cμ er
udefineret. Senere kode skal markere det som udefineret, ikke som et
målt kohærensniveau på nul.

For Tμ > 0 er Cμ = 1 præcis, når der findes en fast operator U med
||U||F = 1 og en ikke-negativ funktion a(λ), sådan at
A(λ) = a(λ)U næsten overalt. Alle ikke-nul bidrag peger samme vej.
Cμ = 0 betyder, at integralet er nul; det betyder ikke, at de enkelte
bidrag er nul.

### 4.2 Skalering og diskret grænse — bevist

Hvis hele familien multipliceres med den samme komplekse konstant c ≠ 0,
så multipliceres Mμ og Tμ med |c|, mens Cμ bevares. Som fysisk perturbation
skal en Hermitisk operator dog normalt skaleres med en reel konstant.

Hvis μ multipliceres med en konstant b > 0, skaleres Mμ og Tμ med b,
mens Cμ bevares. Vi skal derfor angive, om μ er et sandsynlighedsmål,
et tællemål eller et andet positivt mål.

Tællemål på en endelig liste giver præcis

\[
C=\frac{\|\sum_m A_m\|_F}{\sum_m\|A_m\|_F}.
\]

Dette genskaber formen af den historiske statistik. Det genskaber kun
dens konkrete værdi, hvis vi også bruger de samme historiske A_m.

## 5. Gram-kernen og den normaliserede kerne

Vi behandler operatorrummet som et reelt indre-produkt-rum med

\[
(X,Y)=\operatorname{Re}\operatorname{Tr}(X^\dagger Y).
\]

Definér

\[
G(\lambda,\lambda')=(A(\lambda),A(\lambda')).
\]

Hvis begge responser er ikke-nul, defineres

\[
\kappa(\lambda,\lambda')=
\frac{G(\lambda,\lambda')}{\|A(\lambda)\|_F\|A(\lambda')\|_F}.
\]

κ svarer til cosinus til vinklen mellem to pile: +1 betyder samme
retning, −1 modsat retning og 0 vinkelret. Cauchy–Schwarz giver |κ| ≤ 1.

### 5.1 Identitet og positivitet — bevist

Integrabiliteten fra afsnit 4 giver

\[
M_\mu^2=\iint G(\lambda,\lambda')\,d\mu(\lambda)d\mu(\lambda').
\]

For endeligt mange punkter og reelle koefficienter c_i er

\[
\sum_{i,j}c_i c_j G(\lambda_i,\lambda_j)
=\left\|\sum_i c_i A(\lambda_i)\right\|_F^2\ge0.
\]

G er altså en positiv semidefinit kerne. Det samme gælder κ på de
ikke-nul responser, fordi de blot erstattes af enhedsoperatorer.
Negative enkeltværdier af κ er fuldt forenelige med positiv
semidefinithed af hele kernematricen.

Ved nulresponser er κ-formlen udefineret. Til et integraloperatorsystem
kan vi vælge featurefeltet U(λ) = A(λ)/||A(λ)||F på ikke-nul punkter og
U(λ) = 0 ellers, og sætte κ = (U,U'). Det er en udtrykkelig
beregningskonvention, ikke en fysisk vinkel ved nulrespons.

Med denne konvention og endeligt μ er integraloperatoren for κ
positiv, begrænset og kompakt. Faktisk har den endelig rang, højst
dimensionen af det reelle operatorrum: højst 2d² for generelle
komplekse d×d-operatorer og højst d² for Hermitiske operatorer.
Kontinuerte parametre indebærer derfor ikke automatisk uendeligt
mange uafhængige operatorretninger.

For G kræver en tilsvarende begrænset operator på L²(μ) generelt
den ekstra antagelse ∫||A||F² dμ < ∞. Antagelsen om integrabel norm
alene er nok til dobbeltintegral-identiteten, men ikke til denne
L²-operatorpåstand.

Hvis dν = ||A||F dμ/Tμ, er ν et sandsynlighedsmål, og

\[
C_\mu^2=\iint\kappa(\lambda,\lambda')\,d\nu(\lambda)d\nu(\lambda').
\]

C² er dermed et amplitudevægtet gennemsnit af parvis orientering,
ikke generelt det uvægtede gennemsnit af κ under μ.

## 6. Første gennemregnede model: to energitilstande

Vælg et energigab Δ > 0 og en reel kobling v. Vi bruger

\[
H_\varepsilon=
\begin{pmatrix}0&\varepsilon v\\\varepsilon v&\Delta\end{pmatrix}.
\]

Ved ε = 0 er den laveste energitilstand den første basisvektor, og

\[
P=\begin{pmatrix}1&0\\0&0\end{pmatrix}.
\]

De diagonale tal er de to upåvirkede energier. De to øvrige tal er
koblingen, som blander tilstandene, når ε vokser.

### 6.1 Den eksakte projektor

Sæt Dε = √(Δ² + 4ε²v²). Projektoren på den laveste energitilstand er

\[
P_\varepsilon=\frac12
\begin{pmatrix}
1+\Delta/D_\varepsilon&-2\varepsilon v/D_\varepsilon\\
-2\varepsilon v/D_\varepsilon&1-\Delta/D_\varepsilon
\end{pmatrix}.
\]

Formlen fås ved at trække ΔI/2 fra Hamiltonianen. Den resulterende
matrix K opfylder K² = Dε² I/4. Derfor er projektoren på dens negative
egenværdi (I − 2K/Dε)/2. Ved ε = 0 giver dette præcis P ovenfor.

Differentiering ved nul giver

\[
B(v)=\begin{pmatrix}0&-v/\Delta\\-v/\Delta&0\end{pmatrix},\qquad
\|B(v)\|_F^2=2v^2/\Delta^2.
\]

Koblingen v står i tælleren og energigabet Δ i nævneren.
Fordobles v, fordobles responsen. Fordobles Δ, halveres responsen.

### 6.2 Susceptibilitet og lokalt metrisk mål

Med konventionerne i whitepaperet er

\[
\chi=v^2/\Delta^2,\qquad
g=\tfrac12\operatorname{Tr}(B^2)=v^2/\Delta^2.
\]

For kandidatresponsen B er størrelsen altså direkte forbundet med
standard susceptibilitet: ||B||F² = 2χ. Mere generelt gælder
||B(V)||F² = 2 Σ_(a i målgruppen, q udenfor) |V_qa|²/(E_a−E_q)².

Dette er et vigtigt kontrolresultat. En ny betegnelse for responsens
norm gør ikke normen til ny fysik.

### 6.3 Endelig bevægelse og principalvinkel

For de to rank-1-projektorer har vi

\[
\|P_\varepsilon-P\|_F^2
=1-\Delta/D_\varepsilon=2\sin^2\theta.
\]

θ er vinklen mellem de to underrum. For lille |εv|/Δ bliver

\[
\|P_\varepsilon-P\|_F^2
=2\varepsilon^2v^2/\Delta^2+O(\varepsilon^4).
\]

Førsteordensresponsens norm forudsiger derfor den førende ændring
i projektorafstanden. Den eksakte formel er kontrolgrundlaget for
senere kode; approksimationen gælder ved små påvirkninger.

### 6.4 Samme individuelle følsomhed, forskellig samlet organisering

Lad B = B(v), hvor v ≠ 0, og brug to perturbationspunkter med
tællemål.

| Familie | Operatorresponser | M | T | C |
|---|---|---|---|---|
| Samme retning | B, B | 2||B||F | 2||B||F | 1 |
| Modsatte retninger | B, −B | 0 | 2||B||F | 0 |

I begge familier er hver påvirknings susceptibilitet v²/Δ².
De to kernematricer er henholdsvis

\[
\kappa_+=\begin{pmatrix}1&1\\1&1\end{pmatrix},\qquad
\kappa_-=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
\]

Begge har egenværdierne 2 og 0. Deres ledende egenvektorer er dog
henholdsvis (1,1)/√2 og (1,−1)/√2. **Et identisk kernespektrum kan
altså ledsage forskellig samlet kohærens.** Egenfunktionernes forhold
til perturbationsparametrene og ensemblevægtene er også relevant.

Dette eksempel viser, at individuelle følsomheder alene ikke bestemmer
ensemblets cancellation. Det viser hverken fysisk nytte eller uafhængighed
af den fulde quantum-metric-beskrivelse. Den reelle Gram-konstruktion
for B er selv standard tangentgeometri; i et flerparameterproblem
indeholder den fulde metrik også tværled mellem retningerne.

Hvis ±v blot er symmetrisk, middelværdi-nul støj, følger cancellation
allerede af lineariteten B(−V) = −B(V). C = 0 er da forventelig og
udelukker ikke store individuelle udsving eller stor middelkvadreret
underrumsbevægelse. Vi må ikke kalde dette et beskyttet underrum.

## 7. Invarians og måleafhængighed

En fast ændring af ambient basis med unitær U sender H, P og V til
UHU†, UPU† og UVU†. Kandidaten B sendes tilsvarende til UBU†.
Frobeniusnorm og indre produkt bevares, så M, T, C, G og κ bevares
ved samme transformation af hele familien.

En ændring af basis inde i det samme mål-underrum ændrer ikke P.
Derfor er B defineret ved projektorens afledte uafhængig af valget
af intern basis.

Disse udsagn bruger én fælles ambient identifikation af operatorerne.
En forskellig λ-afhængig basisændring ved hvert punkt bevarer ikke
automatisk deres parvise indre produkter. Hvis hvert punkt har eget
bevægeligt rum eller egen frame, skal en regel for sammenligning eller
transport angives først.

En ren ommærkning af parametrene bevarer integralerne, når mål og
operatorfelt transformeres sammen. At genbruge en uniform fordeling
efter en ikke-lineær koordinatændring er generelt et nyt ensemble.

Ved fysisk reweighting dμ' = w(λ)dμ med w ≥ 0 får vi
Sμ' = ∫wA dμ og Tμ' = ∫w||A||F dμ. C ændres generelt.
En positiv konstant w ændrer ikke C. Ikke-konstant reweighting
skal begrundes før udfald ses.

## 8. Hvad er stadig åbent?

| ID | Opgave | Nødvendigt næste materiale eller resultat |
|---|---|---|
| G0-A | Rekonstruér de historiske A_m | Den konkrete definition fra historisk teori og kode |
| G0-B | Vælg eller adskil responskonstruktioner | Præcis sammenligning af historiske A_m og projektortangenten B |
| G0-C | Definér et fysisk ensemble | Perturbationsparametre, deres vægte og begrundelse |
| G0-D | Auditér relationen til fuld metrik | Normer, tværled og kerne under samme parametre og vægte |
| G0-E | Udled stabilitetsgrænser | Norm- og målperturbationer, især når T nærmer sig nul |
| G0-F | Præcisér nulmodeller | Hvilket objekt hver nulmodel ændrer eller bevarer |

En permutation af en liste af responser med ens vægte ændrer ikke M,
T eller C og bevarer kernematricens spektrum. En parameter-shuffle-null
kan derfor kun teste forbindelsen mellem parametre og responser, hvis
det undersøgte objekt faktisk bruger den forbindelse. Den er ikke
automatisk en nulmodel for den globale cancellation-statistik.

## 9. Næste arbejdsgang

1. Find den frosne definition af de historiske A_m i Phase 1–7-materialet.
2. Dokumentér sammenligningen med B uden at omskrive de historiske definitioner.
3. Afklar hvilket fysisk ensemble der skal bruges i de første modeller.
4. Gennemgå 2×2-eksemplet med intuition, symboler og konkrete tal.
5. Udbyg med 3×3 og rank-2 4×4; fastlæg checks før numeriske kørsler.
6. Implementér først herefter de relevante frosne definitioner.

G0 er endnu ikke afsluttet. Denne første ledger etablerer en kandidat
og nogle beviste kontrolresultater; den er ikke en preregistrering eller
en dokumentation af ny uafhængig geometrisk information.

## 10. Versionsnotat

Første ledger på basis af whitepaper v0.2. Introducerer projektortangenten
som udtrykkelig kandidat, gennemregner et 2×2-eksempel og registrerer
forbindelsen til standard susceptibilitet. Historiske A_m er endnu ikke
rekonstrueret. Litteraturreferencer fra whitepaperet er ikke selvstændigt
verificeret her; matematiske resultater ovenfor er udledt i dokumentet.
