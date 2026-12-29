"""Realistic Hindi, Marathi, and Hinglish customer support ticket generator.

Generates diverse, code-mixed support tickets labeled with:
- intent: billing, technical, complaint, general
- urgency: low, medium, high
- language: hi (Hindi Devanagari), mr (Marathi Devanagari), hinglish (Romanized)

Includes combinatorial slot-filling, urgency-conditioned tone/markers,
natural lexical overlap across intents, and stratified 70/15/15 splitting
with zero text leakage across splits.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from indicsupport.config import INTENT_LABELS, LANGUAGE_LABELS, URGENCY_LABELS


@dataclass(frozen=True)
class SlotPool:
    amounts: tuple[str, ...] = ("₹199", "₹499", "₹799", "₹1,299", "₹2,499", "₹4,999", "₹950", "Rs 650")
    payments: tuple[str, ...] = ("UPI", "GPay", "PhonePe", "Paytm", "credit card", "debit card", "netbanking")
    devices: tuple[str, ...] = ("Android app", "iPhone app", "Chrome browser", "mobile app", "desktop site", "tablet")
    orders: tuple[str, ...] = ("#ORD-4821", "#IND-9034", "#TXN-7712", "#REF-3309", "#PKT-5520")
    durations_hi: tuple[str, ...] = ("2 घंटे से", "कल रात से", "3 दिन से", "सुबह से", "पिछले हफ्ते से")
    durations_mr: tuple[str, ...] = ("2 तासांपासून", "काल रात्रीपासून", "3 दिवसांपासून", "सकाळपासून", "मागील आठवड्यापासून")
    durations_hg: tuple[str, ...] = ("2 ghante se", "kal raat se", "3 din se", "subah se", "pichle hafte se")


SLOTS = SlotPool()

# Templates: (language, intent) -> list of core issue templates
# Placeholders: {amt}, {pay}, {dev}, {ord}, {dur}
TEMPLATES: dict[tuple[str, str], list[str]] = {
    # ---------------- HINGLISH ----------------
    ("hinglish", "billing"): [
        "Mera {amt} {pay} se kat gaya par order {ord} confirm nahi hua",
        "Double payment debit ho gaya {pay} se {amt} ka, ek baar check karo",
        "Refund abhi tak account me nahi aaya, {dur} wait kar raha hu order {ord} ke liye",
        "Subscription cancel karne ke baad bhi {amt} auto-debit ho gaya",
        "Invoice me galat GST aur extra {amt} charge dikha raha hai",
        "Coupon code apply kiya tha par full {amt} {pay} se deduct ho gaya",
        "Mera cashback aur wallet balance {ord} cancel hone ke baad wapas nahi mila",
        "Payment failed dikha raha hai {dev} par lekin bank se {amt} kat chuka hai",
        "EMI option select nahi ho raha {pay} par {amt} ke order ke liye",
        "Yearly plan ka renewal {amt} bina notification ke charge kar liya",
        "App crash hone ke baad bhi {pay} se {amt} kat gaya, receipt bhi nahi mili",
    ],
    ("hinglish", "technical"): [
        "{dev} login karte hi crash ho raha hai, {dur} open nahi ho raha",
        "OTP nahi aa raha mobile par jab {dev} me sign in kar raha hu",
        "App update ke baad screen blank ho jaati hai aur payment page load nahi hota",
        "Password reset link expire dikha raha hai baar baar {dev} par",
        "Checkout button click karne par 500 server error aa raha hai {dur}",
        "Video KYC upload karte time {dev} freeze ho jaata hai",
        "Two-factor authentication code invalid bata raha hai har baar",
        "Search filter aur cart sync nahi ho raha {dev} me",
        "Notification alerts band ho gaye hain aur order status refresh nahi hota",
        "File download karne par corrupt PDF open ho rahi hai {dev} me",
        "Order {ord} place karte hi {dev} hang ho gaya aur screen stuck hai",
    ],
    ("hinglish", "complaint"): [
        "Delivery boy ne bina call kiye order {ord} cancel mark kar diya, bahut ghatiya service hai",
        "Order {ord} {dur} delayed hai aur customer care se koi proper reply nahi mil raha",
        "Wrong aur damaged product bheja gaya hai {ord} me, box bhi khula hua tha",
        "Support agent ne call par rude baat ki aur issue solve kiye bina disconnect kar diya",
        "Aapki service bahut slow ho gayi hai, har baar {ord} jaise orders late hote hain",
        "Fake delivery attempt dikha kar mera parcel wapas bhej diya gaya",
        "Return pickup {dur} pending hai, koi lene nahi aa raha",
        "Quality bilkul kharab nikli, jo photo me dikhaya tha wo nahi bheja",
        "Repeatedly ticket raise kar raha hu {dur} par sirf automated reply milta hai",
        "Billing aur delivery dono me itni laparwahi expect nahi thi, refund aur action chahiye",
    ],
    ("hinglish", "general"): [
        "Kya aap bata sakte ho ki naya plan kaise activate karna hai {dev} par",
        "Mujhe apna registered email aur phone number update karna hai account me",
        "Order {ord} ka delivery status aur expected date check karna tha",
        "Kya {pay} se international cards accept hote hain ya sirf Indian cards",
        "Warranty claim karne ka process kya hai, kaunse documents chahiye honge",
        "Account delete karne ya temporarily pause karne ka option kahan milega",
        "GST invoice PDF kahan se download kar sakte hain {dev} me",
        "Bulk order ke liye corporate discount milta hai kya",
        "Customer support timings aur helpline number share kar dijiye",
        "New address add karna hai next delivery ke liye, steps bataiye",
    ],

    # ---------------- HINDI (Devanagari) ----------------
    ("hi", "billing"): [
        "मेरा {amt} {pay} से कट गया लेकिन ऑर्डर {ord} कन्फर्म नहीं हुआ",
        "{pay} से दो बार {amt} का पेमेंट कट गया है, कृपया चेक करें",
        "ऑर्डर {ord} कैंसिल हुए {dur} हो गए लेकिन रिफंड अभी तक नहीं आया",
        "सब्सक्रिप्शन बंद करने के बाद भी {amt} ऑटो-डेबिट हो गया",
        "इनवॉइस में गलत टैक्स और {amt} अतिरिक्त शुल्क दिख रहा है",
        "कूपन कोड लगाने के बाद भी पूरा {amt} {pay} से कट गया",
        "मेरा कैशबैक और वॉलेट बैलेंस {ord} के बाद वापस नहीं मिला",
        "{dev} पर पेमेंट फेल दिखा रहा है पर बैंक से {amt} कट चुके हैं",
        "{amt} के ऑर्डर पर {pay} से ईएमआई विकल्प काम नहीं कर रहा",
        "बिना सूचना के वार्षिक प्लान का {amt} चार्ज कर लिया गया है",
    ],
    ("hi", "technical"): [
        "{dev} पर लॉगिन करते ही ऐप क्रैश हो रहा है, {dur} से यही दिक्कत है",
        "साइन इन करते समय मोबाइल पर ओटीपी नहीं आ रहा है",
        "अपडेट के बाद स्क्रीन सफेद हो जाती है और पेमेंट पेज नहीं खुलता",
        "पासवर्ड रीसेट लिंक बार-बार एक्सपायर बता रहा है {dev} में",
        "चेकआउट बटन दबाने पर 500 सर्वर एरर आ रहा है {dur}",
        "केवाईसी डॉक्यूमेंट अपलोड करते समय {dev} हैंग हो जाता है",
        "टू-फैक्टर ऑथेंटिकेशन कोड हर बार गलत बता रहा है",
        "{dev} में सर्च और कार्ट सही से सिंक नहीं हो रहे हैं",
        "नोटिफिकेशन बंद हो गए हैं और ऑर्डर स्टेटस अपडेट नहीं हो रहा",
        "बिल डाउनलोड करने पर फाइल खुल नहीं रही और एरर दिखा रही है",
    ],
    ("hi", "complaint"): [
        "डिलीवरी एजेंट ने बिना कॉल किए ऑर्डर {ord} कैंसिल कर दिया, बहुत खराब सेवा है",
        "ऑर्डर {ord} {dur} से लेट है और कस्टमर केयर से कोई सही जवाब नहीं मिला",
        "ऑर्डर {ord} में टूटा हुआ और गलत सामान भेजा गया है",
        "सपोर्ट प्रतिनिधि ने बदतमीजी से बात की और बिना मदद किए कॉल काट दिया",
        "आपकी सर्विस बहुत धीमी है, हर बार {ord} जैसे ऑर्डर समय पर नहीं आते",
        "झूठा डिलीवरी प्रयास दिखाकर मेरा पार्सल वापस भेज दिया गया",
        "रिटर्न पिकअप {dur} से पेंडिंग है, कोई लेने नहीं आया",
        "प्रोडक्ट की क्वालिटी बहुत खराब है, विज्ञापन से बिल्कुल अलग है",
        "मैं {dur} से शिकायत कर रहा हूं पर केवल ऑटोमेटेड मैसेज मिल रहा है",
        "बिलिंग और डिलीवरी दोनों में इतनी लापरवाही अस्वीकार्य है",
    ],
    ("hi", "general"): [
        "कृपया बताएं कि {dev} पर नया प्लान कैसे एक्टिवेट करना है",
        "मुझे अपने खाते में रजिस्टर्ड ईमेल और मोबाइल नंबर बदलना है",
        "ऑर्डर {ord} की डिलीवरी स्थिति और संभावित तारीख जाननी थी",
        "क्या {pay} के अलावा इंटरनेशनल कार्ड से भुगतान स्वीकार होता है",
        "वारंटी क्लेम करने की प्रक्रिया क्या है और कौन से दस्तावेज चाहिए",
        "खाता अस्थायी रूप से बंद या डिलीट करने का विकल्प कहां मिलेगा",
        "{dev} से जीएसटी इनवॉइस पीडीएफ कैसे डाउनलोड कर सकते हैं",
        "क्या थोक ऑर्डर के लिए कॉर्पोरेट डिस्काउंट उपलब्ध है",
        "कस्टमर सपोर्ट का समय और हेल्पलाइन नंबर साझा करें",
        "अगली डिलीवरी के लिए नया पता जोड़ने की विधि बताएं",
    ],

    # ---------------- MARATHI (Devanagari) ----------------
    ("mr", "billing"): [
        "माझे {amt} {pay} मधून कट झाले पण ऑर्डर {ord} कन्फर्म झाली नाही",
        "{pay} वरून दोनदा {amt} चे पेमेंट कट झाले आहे, कृपया तपासा",
        "ऑर्डर {ord} रद्द करून {dur} झाले तरी रिफंड अजून आला नाही",
        "सबस्क्रिप्शन बंद केल्यानंतरही {amt} ऑटो-डेबिट झाले आहेत",
        "इनव्हॉइसमध्ये चुकीचा टॅक्स आणि {amt} जास्तीचे शुल्क दिसत आहे",
        "कूपन कोड वापरूनही पूर्ण {amt} {pay} मधून वजा झाले",
        "माझा कॅशबॅक आणि वॉलेट बॅलन्स {ord} नंतर परत मिळाला नाही",
        "{dev} वर पेमेंट फेल दाखवत आहे पण बँकेतून {amt} कट झाले आहेत",
        "{amt} च्या ऑर्डरसाठी {pay} वर ईएमआय पर्याय काम करत नाही",
        "कोणत्याही सूचनेशिवाय वार्षिक प्लॅनचे {amt} आकारले गेले आहेत",
    ],
    ("mr", "technical"): [
        "{dev} वर लॉगिन करताना अॅप क्रॅश होत आहे, {dur} ही समस्या आहे",
        "साइन इन करताना मोबाईलवर ओटीपी येत नाही आहे",
        "अपडेटनंतर स्क्रीन कोरी दिसते आणि पेमेंट पेज लोड होत नाही",
        "पासवर्ड रीसेट लिंक वारंवार एक्सपायर दाखवत आहे {dev} मध्ये",
        "चेकआउट बटण दाबल्यावर 500 सर्व्हर एरर येत आहे {dur}",
        "केवायसी कागदपत्रे अपलोड करताना {dev} हँग होतो",
        "टू-फॅक्टर ऑथेंटिकेशन कोड प्रत्येक वेळी चुकीचा दाखवत आहे",
        "{dev} मध्ये सर्च आणि कार्ट सिंक होत नाही आहे",
        "नोटिफिकेशन येणे बंद झाले आहे आणि ऑर्डर स्टेटस अपडेट होत नाही",
        "पावती डाउनलोड केल्यावर फाईल उघडत नाही आणि एरर येते",
    ],
    ("mr", "complaint"): [
        "डिलिव्हरी बॉयने कॉल न करताच ऑर्डर {ord} रद्द केली, खूपच वाईट सेवा आहे",
        "ऑर्डर {ord} {dur} पासून उशिरा आहे आणि कस्टमर केअरकडून उत्तर मिळत नाही",
        "ऑर्डर {ord} मध्ये चुकीचे आणि खराब झालेले सामान पाठवले आहे",
        "सपोर्ट एजंटने उद्धटपणे बोलून समस्या न सोडवता कॉल बंद केला",
        "तुमची सेवा खूपच संथ आहे, प्रत्येक वेळी {ord} सारख्या ऑर्डर उशिरा येतात",
        "खोटा डिलिव्हरी प्रयत्न दाखवून माझे पार्सल परत पाठवले गेले",
        "रिटर्न पिकअप {dur} पासून प्रलंबित आहे, कोणीही घ्यायला आले नाही",
        "प्रॉडक्टची गुणवत्ता खूपच निकृष्ट आहे, दाखवलेल्या फोटोपेक्षा वेगळे आहे",
        "मी {dur} पासून तक्रार करत आहे पण फक्त ऑटोमेटेड रिप्लाय मिळतो",
        "बिलिंग आणि डिलिव्हरी दोन्हीमध्ये इतका निष्काळजीपणा अपेक्षित नव्हता",
    ],
    ("mr", "general"): [
        "कृपया सांगा की {dev} वर नवीन प्लॅन कसा सुरू करायचा",
        "मला माझ्या खात्यातील नोंदणीकृत ईमेल आणि मोबाईल नंबर बदलायचा आहे",
        "ऑर्डर {ord} ची डिलिव्हरी स्थिती आणि अंदाजे तारीख तपासायची होती",
        "{pay} व्यतिरिक्त आंतरराष्ट्रीय कार्डने पेमेंट स्वीकारले जाते का",
        "वॉरंटी क्लेम करण्याची प्रक्रिया काय आहे आणि कोणती कागदपत्रे लागतात",
        "खाते तात्पुरते बंद किंवा डिलीट करण्याचा पर्याय कुठे मिळेल",
        "{dev} मधून जीएसटी इनव्हॉइस पीडीएफ कशी डाउनलोड करावी",
        "मोठ्या ऑर्डरसाठी कॉर्पोरेट सवलत मिळते का",
        "कस्टमर सपोर्टची वेळ आणि हेल्पलाइन क्रमांक शेअर करा",
        "पुढील डिलिव्हरीसाठी नवीन पत्ता जोडण्याची माहिती द्या",
    ],
}

# Urgency prefixes/suffixes per language
URGENCY_MODIFIERS: dict[tuple[str, str], tuple[list[str], list[str]]] = {
    ("hinglish", "high"): (
        ["URGENT:", "Please turant dekho!", "Bahut zaroori hai,", "Abhi tak nahi hua —", "ASAP help chahiye:"],
        ["jaldi fix karo warna cancel kar dunga!", "please immediately resolve karo.", "aaj hi chahiye!", "bahut loss ho raha hai."],
    ),
    ("hinglish", "medium"): (
        ["Hi team,", "Hello support,", "Sir/Madam,", "Ek issue hai:"],
        ["please check karke bataye.", "kab tak resolve hoga?", "thoda jaldi dekh lijiye.", "update de dijiye."],
    ),
    ("hinglish", "low"): (
        ["Hi,", "Namaste,", "Just checking —", "Jab free ho tab dekhna,"],
        ["koi jaldi nahi hai.", "bas jaankari chahiye thi.", "thanks in advance.", "aaram se reply kar sakte hain."],
    ),
    ("hi", "high"): (
        ["अत्यावश्यक:", "कृपया तुरंत ध्यान दें,", "बहुत जरूरी है —", "अभी तक समाधान नहीं हुआ:"],
        ["कृपया आज ही ठीक करें!", "तुरंत कार्रवाई की जाए।", "बहुत नुकसान हो रहा है।", "जल्द से जल्द रिफंड/समाधान करें।"],
    ),
    ("hi", "medium"): (
        ["नमस्ते टीम,", "हैलो सपोर्ट,", "महोदय,", "एक समस्या है:"],
        ["कृपया जांच करके बताएं।", "कब तक ठीक होगा?", "कृपया अपडेट दें।", "जल्दी मदद करें।"],
    ),
    ("hi", "low"): (
        ["नमस्ते,", "सिर्फ जानकारी के लिए —", "जब समय मिले तब देखें,"],
        ["कोई जल्दी नहीं है।", "बस जानकारी चाहिए थी।", "धन्यवाद।", "सुविधानुसार उत्तर दें।"],
    ),
    ("mr", "high"): (
        ["तातडीचे:", "कृपया लगेच लक्ष द्या,", "खूप महत्त्वाचे आहे —", "अजूनही सुटलेले नाही:"],
        ["कृपया आजच निराकरण करा!", "तातडीने कारवाई करावी.", "खूप त्रास होत आहे.", "लवकरात लवकर मदत करा."],
    ),
    ("mr", "medium"): (
        ["नमस्कार टीम,", "हॅलो सपोर्ट,", "महोदय,", "एक अडचण आहे:"],
        ["कृपया तपासून सांगा.", "कधीपर्यंत सुटेल?", "कृपया अपडेट द्या.", "मदत करावी ही विनंती."],
    ),
    ("mr", "low"): (
        ["नमस्कार,", "फक्त माहितीसाठी —", "वेळ मिळाल्यावर पहा,"],
        ["घाई नाही.", "फक्त माहिती हवी होती.", "धन्यवाद.", "सोयीनुसार उत्तर द्या."],
    ),
}

# Realistic urgency distribution per intent (reflecting real support queues)
INTENT_URGENCY_WEIGHTS: dict[str, dict[str, float]] = {
    "billing": {"high": 0.45, "medium": 0.40, "low": 0.15},
    "technical": {"high": 0.40, "medium": 0.45, "low": 0.15},
    "complaint": {"high": 0.50, "medium": 0.35, "low": 0.15},
    "general": {"high": 0.10, "medium": 0.35, "low": 0.55},
}


def _fill_slots(template: str, lang: str, rng: random.Random) -> str:
    dur_pool = {
        "hi": SLOTS.durations_hi,
        "mr": SLOTS.durations_mr,
        "hinglish": SLOTS.durations_hg,
    }[lang]
    return template.format(
        amt=rng.choice(SLOTS.amounts),
        pay=rng.choice(SLOTS.payments),
        dev=rng.choice(SLOTS.devices),
        ord=rng.choice(SLOTS.orders),
        dur=rng.choice(dur_pool),
    )


def _render_ticket(lang: str, intent: str, urgency: str, rng: random.Random) -> str:
    core = _fill_slots(rng.choice(TEMPLATES[(lang, intent)]), lang, rng)
    prefixes, suffixes = URGENCY_MODIFIERS[(lang, urgency)]

    # Vary surface structure so models don't rely solely on fixed prefix+suffix pairs
    roll = rng.random()
    if roll < 0.35:
        text = f"{rng.choice(prefixes)} {core} {rng.choice(suffixes)}"
    elif roll < 0.70:
        text = f"{core} — {rng.choice(suffixes)}"
    elif roll < 0.90:
        text = f"{rng.choice(prefixes)} {core}."
    else:
        text = core

    # Light realistic punctuation/casing and Hinglish shorthand noise
    if lang == "hinglish":
        if rng.random() < 0.25:
            text = text.lower()
        if rng.random() < 0.30:
            slang_map = {
                "nahi": "nhi",
                "jaldi": "jldi",
                "please": "plz",
                "mera": "mra",
                "karo": "kro",
                "bahut": "bht",
                "paise": "pese",
            }
            for src, dst in slang_map.items():
                if src in text and rng.random() < 0.5:
                    text = text.replace(src, dst, 1)
    return " ".join(text.split())


def generate_tickets(
    total_samples: int = 2400,
    language_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced, deduplicated multilingual support ticket dataset."""
    if not 1500 <= total_samples <= 5000:
        raise ValueError(f"total_samples should be between 1500 and 5000, got {total_samples}")

    rng = random.Random(seed)
    lang_weights = language_weights or {"hinglish": 0.40, "hi": 0.35, "mr": 0.25}
    langs = list(LANGUAGE_LABELS)
    l_probs = [lang_weights[l] for l in langs]

    records: list[dict[str, str | int]] = []
    seen_texts: set[str] = set()
    max_attempts = total_samples * 15
    attempts = 0

    # Cycle evenly across intents to keep intent classes balanced
    intent_idx = 0
    while len(records) < total_samples and attempts < max_attempts:
        attempts += 1
        intent = INTENT_LABELS[intent_idx % len(INTENT_LABELS)]
        lang = rng.choices(langs, weights=l_probs, k=1)[0]

        u_weights = INTENT_URGENCY_WEIGHTS[intent]
        urgency = rng.choices(
            list(URGENCY_LABELS),
            weights=[u_weights[u] for u in URGENCY_LABELS],
            k=1,
        )[0]

        text = _render_ticket(lang, intent, urgency, rng)
        if text in seen_texts:
            continue

        seen_texts.add(text)
        intent_idx += 1
        records.append(
            {
                "ticket_id": f"TKT-{len(records) + 1:05d}",
                "text": text,
                "language": lang,
                "intent": intent,
                "urgency": urgency,
                "source": "synthetic_multilingual_v1",
                "char_len": len(text),
            }
        )

    if len(records) < total_samples:
        raise RuntimeError(
            f"Only generated {len(records)} unique tickets out of {total_samples} requested."
        )

    df = pd.DataFrame(records)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a stratified 70/15/15 split on (intent, urgency, language)."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    strata = df["intent"] + "__" + df["urgency"] + "__" + df["language"]
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=strata,
    )

    temp_strata = temp_df["intent"] + "__" + temp_df["urgency"] + "__" + temp_df["language"]
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_strata,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def generate_and_save_dataset(
    output_dir: Path,
    total_samples: int = 2400,
    language_weights: dict[str, float] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    use_public_seed: bool = False,
    public_seed_samples: int = 600,
) -> dict[str, Path]:
    """Generate hybrid (public seed + synthetic) tickets, split train/val/test, and save CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    if use_public_seed:
        from indicsupport.data.public_seed import load_bitext_hinglish_seed

        raw_dir = output_dir.parent / "raw"
        seed_df = load_bitext_hinglish_seed(
            raw_dir=raw_dir,
            sample_size=public_seed_samples,
            seed=seed,
        )
        frames.append(seed_df)
        synthetic_count = max(1500, total_samples - len(seed_df))
    else:
        synthetic_count = total_samples

    syn_df = generate_tickets(
        total_samples=synthetic_count,
        language_weights=language_weights,
        seed=seed,
    )
    frames.append(syn_df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["text"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    full_df["ticket_id"] = [f"TKT-{i + 1:05d}" for i in range(len(full_df))]
    full_df = full_df[["ticket_id", "text", "language", "intent", "urgency", "source", "char_len"]]

    train_df, val_df, test_df = stratified_split(
        full_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    paths = {
        "full": output_dir / "tickets_full.csv",
        "train": output_dir / "train.csv",
        "val": output_dir / "val.csv",
        "test": output_dir / "test.csv",
    }
    full_df.to_csv(paths["full"], index=False, encoding="utf-8")
    train_df.to_csv(paths["train"], index=False, encoding="utf-8")
    val_df.to_csv(paths["val"], index=False, encoding="utf-8")
    test_df.to_csv(paths["test"], index=False, encoding="utf-8")
    return paths
