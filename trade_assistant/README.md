# AI Trade Assistant: sygnały LONG / SHORT dla akcji (XTB)

Bot samodzielnie przegląda około 200 spółek z USA, GPW i Niemiec. Wybiera te z najmocniejszymi sygnałami LONG lub SHORT i sprawdza newsy, Reddita oraz sytuację na świecie. Potem wysyła alert z ceną wejścia, Stop Lossem, Take Profitem i wielkością pozycji.

> ⚠️ **To narzędzie do analizy, nie gwarancja zysku ani porada inwestycyjna.** Zanim zaryzykujesz pieniądze, zrób backtest i przez kilka tygodni porównuj sygnały z rynkiem na koncie demo XTB.

## Jak to działa

```
 ┌─────────────┐   ┌────────────────────┐   ┌──────────────────┐   ┌──────────────┐
 │ Yahoo       │ → │ Analiza techniczna │ → │ Newsy + Reddit + │ → │ SL / TP /    │ → Telegram
 │ Finance     │   │ ocena -100..+100   │   │ sytuacja na      │   │ wielkość     │   + raport HTML
 │ (~200 spółek)│  │ dla każdej spółki  │   │ świecie (Claude) │   │ pozycji      │
 └─────────────┘   └────────────────────┘   └──────────────────┘   └──────────────┘
```

1. **Filtr płynności:** odrzuca spółki tanie i mało handlowane.
2. **Ocena techniczna** (od -100 do +100):

   | Element | Waga | Co mierzy |
   |---|---|---|
   | Trend | 30 | cena względem EMA50 i EMA200 |
   | Momentum | 25 | MACD i RSI |
   | Wybicie | 20 | przebicie 20-sesyjnego maksimum lub minimum |
   | Wolumen | 10 | czy ruch potwierdza duży obrót |
   | Siła względna | 15 | spółka na tle indeksu (S&P 500, WIG20, DAX) |

   Gdy rynek jest bez trendu (ADX < 18), ocena jest osłabiana. LONG pojawia się tylko powyżej EMA200, a SHORT tylko poniżej niej, więc bot nie gra przeciwko głównemu trendowi.
3. **Newsy i social media:**
   - Źródła: Yahoo Finance, Google News i Reddit.
   - Claude czyta nagłówki i ocenia ich wpływ na kurs.
   - Osobno ocenia **sytuację na świecie**: Fed, cła, geopolitykę, recesję. Ta ocena wzmacnia albo osłabia wszystkie sygnały.
   - Bardzo złe newsy blokują sygnał LONG, a bardzo dobre blokują SHORT.
4. **Ryzyko:**
   - SL = 1,5 × ATR, TP = 2 × ryzyko, czyli R:R 1:2.
   - Wielkość pozycji jest liczona tak, żeby strata na SL wyniosła 1% kapitału.
   - Kurs walut jest przeliczany na PLN.
   - Bot uwzględnia akcje ułamkowe XTB.

## Uruchomienie na komputerze z Windows (odpowiedzi od razu)

1. **Zainstaluj Pythona** ze strony https://www.python.org/downloads/. W pierwszym oknie instalatora **zaznacz „Add python.exe to PATH”**.
2. **Pobierz bota:** https://github.com/AntonyLee17/claudeTrade/archive/refs/heads/main.zip, a potem kliknij plik prawym przyciskiem i wybierz *Wyodrębnij wszystkie*.
3. Otwórz folder `trade_assistant`, kliknij pasek adresu w Eksploratorze, wpisz `cmd` i naciśnij Enter. Otworzy się czarne okno. Wpisz w nim:
   ```
   pip install -r requirements.txt
   copy .env.example .env
   notepad .env
   ```
4. **Uzupełnij `.env` w Notatniku:**
   - `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ANTHROPIC_API_KEY`,
   - `JOURNAL_URL=https://raw.githubusercontent.com/AntonyLee17/claudeTrade/dziennik/dziennik.csv`.

   Zapisz plik (Ctrl+S).
5. **Uruchom bota:** kliknij dwukrotnie `start_bot.bat`. Na Telegram przyjdzie wiadomość „🟢 Bot uruchomiony na komputerze”.
6. **Automatyczny start z Windows:** naciśnij Win+R, wpisz `shell:startup` i naciśnij Enter. Do otwartego folderu przeciągnij **prawym** przyciskiem myszy plik `start_bot.bat` i wybierz *Utwórz skróty tutaj*.
7. **Wyłącz usypianie komputera:** *Ustawienia → System → Zasilanie → Ekran i uśpienie*, a przy zasilaniu z sieci ustaw uśpienie na *Nigdy*.

`start_bot.bat` uruchamia `python main.py serve`. To pełny tryb autonomiczny, który robi trzy rzeczy:
- odpowiada w Telegramie od razu,
- co 5 minut wysyła ważne newsy,
- w dni robocze o `SCAN_TIME` (domyślnie 22:40 czasu komputera) robi skan sygnałów i rozlicza dziennik wyników w `output/dziennik.csv`.

Jeśli komputer był o tej porze wyłączony, skan wykona się po włączeniu, tego samego dnia.

Automatyczny harmonogram na GitHubie jest wyłączony, bo GitHub uruchamiał go zawodnie. Workflowy nadal możesz odpalić ręcznie w zakładce *Actions*.

## Instalacja

Potrzebny jest Python 3.10 lub nowszy.

```bash
cd trade_assistant
pip install -r requirements.txt
cp .env.example .env      # uzupełnij ustawienia
```

## Użycie

```bash
python main.py scan        # jednorazowy skan: wynik w konsoli, output/report.html i na Telegramie
python main.py run         # tryb autonomiczny: skan co LOOP_MINUTES, każdy sygnał wysyłany raz dziennie
python main.py news        # newsy na bieżąco: sprawdza media co 5 min, ważne wysyła na Telegram
python main.py bot         # rozmowa w Telegramie: /analiza NVDA, /rynek pl, /newsy TSLA, /wyniki
python main.py wyniki      # dziennik: ile zarobiły wysłane sygnały
python main.py backtest    # test strategii na 5 latach historii
python main.py backtest --tickers AAPL,NVDA,PKN.WA --period 10y
```

## Rozmowa z botem w Telegramie

**Pisz normalnie, jak do analityka.** Claude sam uruchamia potrzebne narzędzia (analiza spółki, newsy,
skan rynku, sytuacja na świecie, dziennik) i odpowiada po polsku. Pamięta kilka ostatnich wiadomości,
więc możesz dopytywać („a orlen?”, „a co z newsami?”). Po 30 minutach przerwy zaczyna od nowa, `/nowa` resetuje od razu.
Przykłady: „co sądzisz o orlenie?”, „czy to dobry moment na nvidię?”, „co ciekawego dziś na GPW?”, „jak idą moje sygnały?”.
Wymaga `ANTHROPIC_API_KEY`; rozmowa używa modelu `CLAUDE_MODEL`. Bez klucza działa jak dawniej (komendy i same nazwy spółek).

Skróty, które działają zawsze:

| Wiadomość | Co dostajesz |
|---|---|
| `/analiza NVDA` | analiza spółki: ocena techniczna, składowe, trend, newsy (Claude) i plan z SL/TP, jeśli jest sygnał |
| `/analiza AAPL PKN.WA SAP.DE` | do 5 spółek naraz |
| `orlen`, `cd projekt`, `NVDA` | bez klucza Claude: sama nazwa albo ticker działa jak `/analiza` |
| `/nowa` | zacznij rozmowę od nowa |
| `/rynek pl` | skan całego rynku: `us`, `us_full`, `pl`, `de` |
| `/newsy TSLA` | najnowsze nagłówki o spółce z oceną |
| `/wyniki` | dziennik: ile zarobiły wysłane sygnały |
| `/pomoc` | lista komend |

Bot odpowiada **tylko na wiadomości z Twojego czatu** (`TELEGRAM_CHAT_ID`), więc obcy nie mogą go używać.

Bot może działać na dwa sposoby:
- **W GitHub Actions** (workflow *Telegram bot*): sprawdza wiadomości co około 5 minut, codziennie w godzinach 5:00-23:00 UTC. Odpowiedź przychodzi z opóźnieniem 5-15 minut.
- **Na własnym komputerze:** `python main.py bot`. Odpowiada od razu, ale komputer musi być włączony.

## Dziennik wyników sygnałów

Każdy wysłany sygnał trafia do dziennika. Przy kolejnych skanach bot sprawdza, co by się stało, gdybyś go zagrał:

- **wejście:** po cenie otwarcia sesji następnej po sygnale,
- **wyjście:** na Stop Loss albo Take Profit z alertu, a jeśli żadnego nie osiągnie, po 20 sesjach (`JOURNAL_MAX_HOLD`),
- **koszt:** od wyniku odejmowany jest spread,
- **brak duplikatów:** ta sama spółka w tym samym kierunku nie jest dopisywana drugi raz, dopóki pozycja jest otwarta.

Wynik liczony jest w **R**: 1R to kwota ryzykowana na Stop Lossie. +2R oznacza zysk dwa razy większy niż ryzyko.

Gdzie zobaczysz wyniki:
- **wieczorny alert** zawiera listę sygnałów rozliczonych tego dnia,
- **`/wyniki` w Telegramie** albo `python main.py wyniki` pokazuje trafność, średni i łączny wynik w R (z przeliczeniem na PLN), wyniki osobno dla LONG/SHORT i każdego rynku oraz otwarte pozycje,
- **plik `dziennik.csv`** na gałęzi `dziennik` w repozytorium. W GitHub Actions bot sam go tam zapisuje, a lokalnie trafia do `output/dziennik.csv`.

## Newsy na bieżąco (co 5 minut)

`python main.py news` co 5 minut sprawdza:
- **media:** CNBC, MarketWatch, Yahoo Finance, Bankier.pl,
- **Google News:** rynek, Fed, cła, GPW,
- **Reddit:** r/wallstreetbets, r/stocks, r/StockMarket, r/investing.

Wysyła na Telegram **tylko nowe i ważne** wiadomości. Przykład:

```
📰 Ważne newsy (14:35)

🔴 [85/100] TSLA
   Tesla wycofuje 200 tys. aut z powodu wady hamulców - ryzyko kosztów i spadku zaufania.
   ↳ CNBC: Tesla recalls 200,000 vehicles over brake issue
   ⚠️ Masz sygnał LONG na TSLA - news jest PRZECIWNY
```

- **Ocena:** każdy nagłówek dostaje ważność (0-100), wpływ na kurs (+/-) i listę spółek, których dotyczy.
- **Ostrzeżenia:** jeśli news dotyczy spółki z Twoich ostatnich sygnałów, dostajesz ostrzeżenie, czy go wspiera, czy jest przeciwny.
- **Bez powtórek:** ten sam news nie przychodzi dwa razy. Przy pierwszym uruchomieniu bot tylko zapamiętuje obecne nagłówki, a alerty zaczyna wysyłać od następnego cyklu.
- **Koszt Claude'a:** do Claude'a trafiają tylko nagłówki z oznakami ważności, czyli słowami typu Fed, wyniki, przejęcie, cła albo spółka z listy obserwowanych. Pozostałe są pomijane bez kosztu. Szacunkowo wychodzi kilka dolarów dziennie na `claude-opus-5-5` i kilka centów na `NEWS_MODEL=claude-haiku-5-5`.
- **Najbardziej punktualnie** działa na własnym komputerze albo serwerze (np. VPS za kilkanaście zł miesięcznie): `python main.py news`.

## Zarządzanie ryzykiem (strażnik ryzyka)

Bot nie wchodzi w każdy sygnał. Zanim sygnał trafi do Ciebie i do dziennika, przechodzi dwa sita.

**1. Jakość sygnału:**
- ocena musi wynosić co najmniej 65 punktów (`SIGNAL_THRESHOLD`, wcześniej 55),
- ADX co najmniej 20, żeby nie grać w rynku bez kierunku (`MIN_ADX`),
- stop nie dalej niż 8% od ceny, żeby odpadały spółki zbyt zmienne (`MAX_STOP_PCT`),
- kierunek zgodny z całym rynkiem: LONG tylko, gdy indeks (S&P 500, WIG20, DAX) jest nad EMA200, a SHORT nie w czasie zdrowej hossy na indeksie (`MARKET_FILTER`).

**2. Portfel jako całość (liczony z dziennika):**
- najwyżej 6 otwartych pozycji, czyli łączne ryzyko około 6% kapitału (`MAX_OPEN_POSITIONS`),
- najwyżej 3 nowe wejścia dziennie (`MAX_NEW_PER_DAY`), wybierane od najmocniejszych,
- najwyżej 3 pozycje na jednym rynku (`MAX_PER_MARKET`) i 4 w jednym kierunku (`MAX_SAME_DIRECTION`),
- bez drugiej pozycji na tej samej spółce,
- **hamulec:** po 3 stratach z rzędu albo -3 R w ostatnich 10 transakcjach ryzyko na transakcję spada o połowę, dopóki wyniki się nie poprawią (`RISK_BRAKE`).

W raporcie i w panelu widać stan portfela oraz listę **odpuszczonych** sygnałów z powodem, więc wiadomo, że bot odpuścił świadomie.

`/porownanie 5y` porównuje też obecne zasady z poprzednimi, luźniejszymi (próg 55, bez filtrów). Limity portfela nie są częścią backtestu, bo backtest liczy każdą spółkę osobno.

### Uczące się sito

Sito nie jest stałe, tylko uczy się na wynikach (`LEARNING=true`, `assistant/learning.py`):

- **Każdy odrzucony sygnał** trafia do „dziennika cieni” (`output/sito_dziennik.csv`) z powodem odrzucenia: za niska ocena, słaby trend, za duża zmienność, pod prąd indeksu, newsy przeciw albo limity portfela. Cień jest rozliczany jak prawdziwa pozycja, więc wiadomo, co by było, gdyby bot wszedł.
- Bot uczy się **w trakcie sesji**: w dni robocze co godzinę (9-22) rozlicza pozycje i cienie na bieżących cenach, a dodatkowo przy wieczornym skanie.
- **Luzowanie:** jeśli sygnały odrzucone przez jakiś filtr wyraźnie zarabiałyby (średnio ponad +0,15 R i lepiej niż przepuszczone, co najmniej 20 transakcji), filtr luzuje się o jeden krok.
- **Zaostrzanie:** jeśli najsłabsze przepuszczone sygnały, tuż nad progiem, wyraźnie tracą (poniżej -0,15 R, co najmniej 15 transakcji), filtr się zaostrza.
- **Blokada grup:** seria strat w grupie rynek + kierunek (np. SHORT na GPW) blokuje tę grupę. Odblokowuje ją poprawa wyników w cieniu.
- **Szybki start na historii:** przy pierwszym treningu modelu ML sito od razu ustawia progi na danych z kilku lat (tysiące transakcji). Zmienia próg tylko wtedy, gdy wynik poprawia się o co najmniej 0,03 R na transakcję w całym okresie i w obu połowach historii, przy co najmniej 150 transakcjach. Potem nowe transakcje korygują progi na bieżąco. Po `/reset tak` start na historii robi się od nowa (przy najbliższym `/trenuj`).
- **Więcej danych z bieżącego rynku:** bot śledzi w cieniu do 15 odrzuconych sygnałów z każdego powodu na skan (`SHADOWS_PER_CODE`).
- **Cel skuteczności (`TARGET_WIN_RATE`, domyślnie 50%):** przy pełnym treningu bot sprawdza na historii 96 wariantów: TP (0,75–2R) × SL (1,5–3×ATR) × stop na zysku (brak / po +0,75R / po +1R) × wyjście przy zepsutej tezie, a potem dla wybranego limit czasu w pozycji (10–40 sesji). Wybiera wariant, który wygrywa co najmniej 50% transakcji w całym okresie i w obu połowach historii, a przy tym ma najwyższy średni wynik w R (musi być na plusie). Gdy żaden wariant nie spełnia celu bez straty, ustawienia zostają bez zmian. Tabela: `/skutecznosc`. `TARGET_WIN_RATE=0` wyłącza.
- **Stop na zysku (`BE_TRIGGER_R`, `BE_LOCK_R`):** gdy cena przejdzie +X R, stop idzie na wejście + koszty XTB + 0,1R, więc taka pozycja kończy się na plusie. Bot pisze na Telegramie „🔒 przesuń Stop Loss na …” - przestaw go w XTB.
- **GPW:** `pl` = WIG20 + mWIG40 + sWIG80 (~110 spółek; za mało płynne odpadają przez `MIN_AVG_TURNOVER`), `pl20` = tylko WIG20.
- **Jak przyspieszyć naukę:** `MARKETS=us_full,pl,de` (całe S&P 500) i `ML_PERIOD=10y` dają kilka razy więcej przykładów. Potem `/trenuj`.
- **Bezpieczniki:** jeden krok naraz, granice (ocena 55-80, ADX 14-30, stop 5-12%), a po każdej zmianie liczą się tylko transakcje zawarte po niej.

Każdą zmianę bot zgłasza w Telegramie („🧠 Sito nauczyło się…”). `/sito` pokazuje aktualne progi, wyniki odrzuconych sygnałów i historię zmian.

**Reset:** `/reset tak` w Telegramie (albo `python main.py reset`) zeruje pozycje bota i naukę sita. Stare pliki nie są kasowane, tylko trafiają do `output/` z dopiskiem `_archiwum_<data>`.

### Uczenie maszynowe (model szansy zysku)

Oprócz sita bot ma model uczenia maszynowego (`ML=true`, `assistant/ml.py`), który dla każdego sygnału przewiduje **szansę zysku**.

- **Dane:** każdy przykład to sygnał z 17 cechami z dnia sygnału (trend, momentum, wybicie, wolumen, siła względna, ADX, RSI, zmienność, odległość od średnich, reżim trendu, zgodność z indeksem…) i z wynikiem rozliczonym jak w dzienniku. Źródła: kilka lat historii (`ML_PERIOD`, zwykle kilka tysięcy transakcji), wszystkie prawdziwe sygnały bota i wszystkie cienie sita. Transakcje bota mają 3× większą wagę, bo opisują bieżący rynek.
- **Bez zaglądania w przyszłość:** cechy liczone są tylko z danych do dnia sygnału, co sprawdzają testy.
- **Walidacja chronologiczna:** 60% najstarszych danych do nauki, 15% do wyboru progu, 25% najnowszych do testu, z 30-dniową przerwą między częściami.
- **Model musi zasłużyć na włączenie:** działa tylko wtedy, gdy na danych testowych, których nigdy nie widział, wybrane przez niego sygnały zarabiają wyraźnie więcej niż obecna strategia (co najmniej +0,05 R na transakcję i AUC > 0,52). Inaczej bot działa bez niego i pisze to wprost.
- **Ciągła nauka:** model trenuje się od razu przy pierwszym uruchomieniu, potem co tydzień (w nocy albo w weekend) na powiększonym zbiorze.
- **Przejrzystość:** to regresja logistyczna z regularyzacją. Przy każdym sygnale widać szansę zysku i cechy, które ją podniosły albo obniżyły, np. „model ML: szansa zysku 52% (pomaga: wybicie, siła względna; szkodzi: zmienność)”.

`/model` pokazuje wyniki testu, `/trenuj` trenuje model od nowa (kilka minut). Z wiersza poleceń: `python main.py model` i `python main.py trenuj`.

### Wyjście z pozycji: trailing stop i zepsuta teza

Dwie lekcje z *Market Wizards*: tnij straty szybko i pozwól zyskom rosnąć, a gdy powód wejścia znika, wyjdź, nie czekając na stop.

- **Trailing stop** (`EXIT_MODE=trail`): zamiast stałego TP na 2R stop podąża za ceną (najlepsza cena od wejścia minus `TRAIL_ATR` × ATR). Po zysku +1R stop nie spada poniżej ceny wejścia, a sam stop tylko się zacieśnia. Gdy stop się przesunie, bot pisze w Telegramie „🔁 przesuń Stop Loss na …”, bo zlecenia w XTB ustawiasz sam.
- **Zepsuta teza** (`THESIS_EXIT=true`): gdy trend odwróci się przeciw pozycji, bot pisze „🧭 zamknij na najbliższym otwarciu”, nawet jeśli stop nie został trafiony.
- **Bot sam wybiera sposób wyjścia** (gdy `LEARNING=true`): przy odświeżaniu danych do uczenia maszynowego (co ok. 30 dni) porównuje stały TP, trailing, zepsutą tezę i ich połączenie na tej samej historii. Zmienia sposób wyjścia tylko wtedy, gdy nowy jest lepszy w całym okresie i w obu jego połowach. Wynik widać w `/model` i `/sito`.
- `/porownanie 5y` pokazuje wszystkie warianty obok siebie.

## Trend i Ichimoku

Bot codziennie sprawdza, czy spółka jest w trendzie. Trend wymaga spełnienia wszystkich warunków: ADX ≥ 25,
EMA 50 i EMA 200 w jednym kierunku, EMA 50 nachylona zgodnie z trendem i cena poza chmurą Ichimoku
(cena w chmurze oznacza brak trendu). „Mocny” trend wymaga ponadto ADX ≥ 35 i pełnego potwierdzenia Ichimoku
(Tenkan/Kijun, kolor chmury przed ceną, Chikou).

| Ikona | Znaczenie |
|---|---|
| 🌤️ | mocny trend wzrostowy |
| 🌥️ | trend wzrostowy |
| 🌧️ | trend spadkowy |
| ⛈️ | mocny trend spadkowy |
| (brak) | konsolidacja: Ichimoku nie jest brane pod uwagę |

Ikony są w alertach, w `/analiza`, w rozmowie i w panelu. Na wykresie w panelu chmura Ichimoku (z przedłużeniem
26 sesji do przodu), Tenkan i Kijun **pokazują się tylko przy trendzie**. Przycisk „Ichimoku” pozwala je włączyć ręcznie.

**Czy to poprawia sygnały?** Najpierw sprawdź na historii: `python main.py porownanie --period 5y`
albo `/porownanie 5y` w Telegramie. Bot porównuje cztery warianty (obecna strategia, tylko w trendzie,
trend + Ichimoku, Ichimoku bez filtra) na tych samych danych, osobno w pierwszej i drugiej połowie okresu.
Wariant poleca tylko wtedy, gdy jest lepszy w całym okresie **i** w obu połowach. Włączasz go w `.env`:
`TREND_FILTER=true` i/lub `ICHIMOKU_SCORE=true` (domyślnie wyłączone).

## Panel na komputerze (ikona claudeTrade)

Po pierwszym uruchomieniu bota na Windowsie na pulpicie pojawia się ikona **claudeTrade**. Otwiera ona panel
w osobnym oknie, jak aplikację. Jeśli bot nie działa, ikona najpierw go uruchamia. Panel pokazuje:

- **ceny na żywo** indeksów (S&P 500, Nasdaq, WIG20, DAX) i kursów USD/PLN, EUR/PLN;
- **sygnały z ostatniego skanu** z aktualną ceną i paskiem postępu między SL a TP (kliknij wiersz, żeby zobaczyć uzasadnienie);
- **otwarte pozycje z dziennika** z bieżącym wynikiem w R;
- **wyniki sygnałów**: skuteczność, średni wynik, zysk w zł, ostatnio zamknięte pozycje;
- **newsy na żywo** z oceną ważności i znaczkiem wiarygodności (✅ / 🟦 / ⚠️ / 🚫), z filtrami;
- **okno rozmowy**, które działa jak czat w Telegramie.

Panel działa pod adresem `http://127.0.0.1:8765` i jest dostępny tylko z tego komputera.
Odświeża się co 30 s, a ceny i otwarte wykresy co minutę (Yahoo, opóźnienie ok. 15 min); spółki z USA z kluczem Finnhub na żywo, także ostatnia świeca na wykresie. Port zmienisz w `.env`: `DASHBOARD_PORT`.

**Bez okna konsoli.** Ikona uruchamia `assets/claudeTrade.vbs` przez `wscript.exe`: bot startuje w tle i nie widać
żadnego czarnego okna. Wyłączasz go przyciskiem **⏻** w prawym górnym rogu panelu. Błędy bot zapisuje w `output/bot.log`.
Starą ikonę (otwierała okno cmd) bot sam podmieni przy pierwszym starcie po aktualizacji; od razu: `python main.py ikona`.
`claudeTrade.bat` i `start_bot.bat` nadal działają, jeśli wolisz widzieć okno.

## Automatyczne aktualizacje

`start_bot.bat` przed każdym startem uruchamia `update.py`, który sprawdza, czy na GitHubie (gałąź `main`) jest nowa
wersja. Jeśli jest, pobiera ją i podmienia pliki programu (`assistant/`, `main.py`, `requirements.txt`...).
W razie potrzeby doinstalowuje nowe biblioteki. Działający bot sprawdza to też co 10 minut: gdy pojawi się nowa wersja,
pisze w Telegramie „🔄 aktualizuję się” i po minucie wraca już z nową wersją. Nie dzieje się to w trakcie wieczornego skanu.
Od razu: napisz do bota `/aktualizuj` (albo po prostu „aktualizuj”).

Aktualizacja **nie rusza** Twojego `.env`, dziennika ani folderu `output/`. Wyłączenie: `AUTO_UPDATE=false` w `.env`.

## Skuteczność: koszty, wyniki kwartalne, sektory, wielkość pozycji

- **Prawdziwe koszty XTB.** Wyniki w dzienniku, backteście i nauce modelu liczą koszt zależny od rynku:
  GPW ok. 0,2%, USA i Niemcy ok. 1,2% (przewalutowanie PLN ok. 0,5% w każdą stronę + spread). Dzięki temu bot nie uczy się
  na zbyt różowych wynikach (`COST_PL`, `COST_US`, `COST_DE`).
- **Filtr kosztów.** Koszt liczony w jednostkach ryzyka: koszt % / odległość Stop Loss %. Przy koncie w PLN akcja z USA
  ze stopem 3% kosztuje ok. 0,4 R na transakcję - to zjada całą przewagę strategii. Bot odrzuca sygnały droższe niż
  `MAX_COST_R` (0,2 R), więc zostają GPW i spółki o szerszym ruchu. Sito koryguje próg (0,1–0,4) na historii
  i na wynikach odrzuconych sygnałów. W uzasadnieniu sygnału: „koszt XTB ~0,12 R”.
- **Wyniki kwartalne.** Bot nie otwiera pozycji na 5 dni przed publikacją wyników (`EARNINGS_BLOCK_DAYS`) i ostrzega
  w Telegramie, gdy otwarta pozycja ma wyniki za 2 dni lub mniej. Daty: Finnhub (USA, z kluczem) albo Yahoo.
- **Limit sektora.** Najwyżej 2 pozycje z jednej branży (`MAX_PER_SECTOR`), np. nie cztery spółki technologiczne naraz.
- **Wielkość pozycji wg jakości.** Sygnał mocno nad progiem i z wysoką szansą wg modelu ML dostaje do 1,25× ryzyka,
  sygnał tuż nad progiem 0,5–0,75× (`QUALITY_SIZING`). Powód widać w uzasadnieniu sygnału.
- **Potwierdzenie tygodniowe.** Filtr „LONG tylko w trendzie wzrostowym na wykresie tygodniowym” (i odwrotnie dla SHORT).
  Bot co tydzień sprawdza go na historii i włącza tylko wtedy, gdy stabilnie poprawia wynik w obu połowach okresu.
- **Przewidywany czas trzymania.** Przy każdym sygnale i otwartej pozycji bot podaje, ile sesji zwykle trwały
  podobne pozycje w historii (ten sam rynek, kierunek i podobna siła sygnału): typowy zakres, mediana i limit czasu,
  w dniach kalendarzowych. W panelu przy pozycji widać np. „4 z ~12 dni”.
- **Raport tygodnia.** W piątek po wieczornym skanie bot wysyła podsumowanie: wynik tygodnia, najlepsza i najgorsza
  pozycja, co zmieniło sito, stan modelu ML. Na żądanie: `/raport`.

## Ceny na żywo (USA)

Domyślnie ceny w panelu są z Yahoo (opóźnienie ok. 15 min, odświeżane co minutę). Z darmowym kluczem z
[finnhub.io](https://finnhub.io) (`FINNHUB_KEY` w `.env`) ceny **spółek z USA** płyną co do sekundy:

- w panelu przy cenie świeci zielona kropka, a cena, wynik w R i pasek postępu zmieniają się co 2 s;
- gdy cena otwartej pozycji dotknie **Stop Loss** albo **Take Profit**, bot od razu pisze w Telegramie
  (każdy poziom raz; wyłączenie: `LIVE_ALERTS=false`). Oficjalnie dziennik rozlicza pozycje i tak po zamknięciu sesji.

Na żywo są też **USD/PLN i EUR/PLN** (Finnhub forex) oraz S&P 500 i Nasdaq 100 w górnym pasku (fundusze SPY i QQQ, w godzinach sesji USA).
GPW, WIG20 i DAX zostają z opóźnieniem ok. 15 min (odświeżane co minutę): dane na żywo z tych giełd są płatne.
Darmowe konto Finnhub śledzi do 50 spółek naraz - bot wybiera te z sygnałów i otwartych pozycji.

## Kopia zapasowa pamięci bota

Cała wiedza bota (dziennik pozycji, sito, model ML) leży w `output/`. Aktualizacje jej nie ruszają, ale dysk może paść,
a folder można przez pomyłkę usunąć. Dlatego bot **raz dziennie** pakuje `output/` do pliku
`claudeTrade_RRRR-MM-DD.zip` **poza folderem bota**: domyślnie w `OneDrive\claudeTrade_kopie` (kopia trafia też do chmury),
a bez OneDrive w `Dokumenty\claudeTrade_kopie`. Trzyma 30 ostatnich kopii (`BACKUP_KEEP`), inny folder: `BACKUP_DIR`.

- Telegram: `/kopia` pokazuje, gdzie są kopie; `/kopia teraz` robi kopię od razu.
- Komputer: `python main.py kopia`.
- **Przywracanie:** wyłącz bota (⏻ w panelu) i w folderze bota uruchom `python main.py przywroc`.
  Bot wgra najnowszą kopię, a obecny `output/` odłoży obok jako `output_przed_przywroceniem_...`.

## Ochrona przed fake newsami

Bot nie wierzy pojedynczym nagłówkom:

- **Waga źródeł.** Agencje i oficjalne komunikaty (Reuters, Bloomberg, AP, PAP, ESPI/EBI, komunikaty spółek)
  ważą najwięcej. Duże media (CNBC, MarketWatch, Bankier, Parkiet...) ważą mniej, a nieznane portale jeszcze mniej.
  **Reddit to nastroje, nie fakty.** Przy newsach z Google News bot rozpoznaje prawdziwego wydawcę („... - Reuters”).
- **Potwierdzenie.** Ważny news idzie od razu, gdy podaje go **2+ niezależnych wydawców** albo agencja.
  Pojedyncze doniesienie czeka do `NEWS_CONFIRM_WAIT_MIN` (15 min) na drugie źródło. Claude szuka tego samego
  wydarzenia także w innych językach. Każdy alert ma oznaczenie:
  - ✅ potwierdzone: 3 źródła (CNBC, Reuters, Bankier.pl)
  - 🟦 1 źródło, ale wiarygodne (agencja)
  - ⚠️ niepotwierdzone, tylko 1 źródło: traktuj ostrożnie
  - 🚫 PLOTKA: tylko Reddit; alert tylko przy bardzo głośnych plotkach (ważność 85+), resztę bot pomija
- **Twarda zasada.** Na sygnały LONG/SHORT (ocena, blokada przy złych newsach) wpływają **tylko newsy potwierdzone
  albo z agencji**. Niepotwierdzone i Reddit nigdy nie zmieniają ani nie blokują sygnału.
- To samo wydarzenie z kilku serwisów przychodzi jako **jeden** alert i nie powtarza się przez dobę.

## Alerty na Telegram (5 minut)

1. W Telegramie napisz do **@BotFather** komendę `/newbot` i skopiuj token.
2. Napisz cokolwiek do swojego nowego bota.
3. Otwórz `https://api.telegram.org/bot<TOKEN>/getUpdates` i odczytaj `chat.id`.
4. Wpisz oba w `.env`: `TELEGRAM_BOT_TOKEN` i `TELEGRAM_CHAT_ID`.

## Claude (analiza newsów)

Bez klucza bot też działa, ale używa prostej analizy słownikowej. Żeby newsy oceniał Claude:

```bash
ant auth login            # albo ustaw ANTHROPIC_API_KEY w .env
```

Klucz utworzysz na https://platform.claude.com. Koszt to zwykle kilka centów za skan, bo Claude analizuje tylko najlepszych kandydatów, a nie wszystkie spółki.

## W pełni autonomicznie, bez własnego komputera (GitHub Actions)

Dwa workflowy działają same:

- **Trade signals** (`.github/workflows/trade-signals.yml`): wieczorny skan sygnałów, opisany niżej.
- **News watch** (`.github/workflows/news-watch.yml`): newsy co 5 minut w dni robocze w godzinach 6:00-22:00 UTC. GitHub nie gwarantuje punktualności, więc przy dużym ruchu cykl może się spóźnić o kilka do kilkunastu minut. W repozytorium publicznym GitHub Actions jest darmowe.

Plik `.github/workflows/trade-signals.yml` uruchamia skan w dni robocze o 21:40 UTC, czyli po zamknięciu sesji w USA. Raport zapisuje się w zakładce *Actions → Artifacts*. Konfiguracja:

1. W repozytorium wejdź w **Settings → Secrets and variables → Actions → New repository secret** i dodaj: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ANTHROPIC_API_KEY` (opcjonalnie).
2. Opcjonalnie dodaj w zakładce *Variables* wartości `MARKETS` i `ACCOUNT_SIZE`.
3. Workflow musi być na domyślnej gałęzi repozytorium (main). Ręcznie uruchomisz go przez *Actions → Trade signals → Run workflow*.

## Najważniejsze ustawienia (.env)

| Zmienna | Domyślnie | Opis |
|---|---|---|
| `MARKETS` | `us,pl,de` | `us_full` = całe S&P 500 |
| `EXTRA_TICKERS` | - | własne spółki, np. `PLTR,CDR.WA,RHM.DE` |
| `INTERVAL` | `1d` | `1d` swing, `1h` daytrading |
| `DATA_FALLBACK` | `true` | Stooq.pl jako zapas, gdy Yahoo nie zwróci danych |
| `SIGNAL_THRESHOLD` | `65` | wyżej = mniej sygnałów, ale mocniejszych |
| `ALLOW_SHORT` | `true` | SHORT na XTB wymaga **CFD na akcje** (zwykłych akcji nie da się sprzedać na krótko) |
| `ACCOUNT_SIZE` | `10000` | kapitał w PLN |
| `RISK_PER_TRADE_PCT` | `1` | maksymalna strata na transakcję (% kapitału) |
| `MAX_OPEN_POSITIONS` | `6` | limit otwartych pozycji (strażnik ryzyka) |
| `MAX_NEW_PER_DAY` | `3` | limit nowych wejść dziennie |
| `NEWS_ALERT_MIN` | `65` | minimalna ważność newsa do alertu |
| `WATCHLIST` | 10 dużych spółek z USA | spółki śledzone szczególnie w newsach |
| `NEWS_MODEL` | `claude-opus-5-5` | model do oceny newsów (`claude-haiku-5-5` = taniej) |

## Ograniczenia, o których musisz wiedzieć

- **XTB nie ma już publicznego API**, więc bot tylko podaje sygnały, a zlecenia składasz ręcznie w xStation.
- **Dane pochodzą z Yahoo Finance.** Gdy Yahoo nie zwróci danych dla jakiejś spółki, bot pobiera ją ze **Stooq.pl** (tylko świece dzienne, wyłączysz to przez `DATA_FALLBACK=false`). Oba źródła są darmowe i nieoficjalne. Ceny mogą się minimalnie różnić od kursów XTB ze względu na spread.
- Backtest nie uwzględnia newsów, bo nie ma archiwum nagłówków. Mierzy tylko część techniczną.
- CFD to dźwignia i opłaty swapowe za trzymanie pozycji przez noc. Przy SHORT na CFD licz się z kosztem swapu.
- Skan w trakcie sesji używa jeszcze niezamkniętej świecy dziennej. Najbardziej wiarygodny jest skan po zamknięciu sesji.

## Testy

```bash
python -m pytest -q tests
```
