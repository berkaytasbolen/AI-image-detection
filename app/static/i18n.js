// Arayüz metinleri. HTML'deki data-i18n öğeleri ve app.js buradan beslenir.
const TEXTS = {
  tr: {
    title: "Sahimi: görsel gerçek mi, yapay mı?",
    home: "Ana sayfa", language: "Dil", theme: "Koyu tema",
    loading: "Model yükleniyor…", offline: "Sunucuya ulaşılamıyor", load_failed: (e) => `Model yüklenemedi: ${e}`,
    hero1: "Sahi mi?", hero2: "Yükle, öğren.",
    lead: "Sahimi, görsele 0 ile 100 arasında bir yapaylık skoru verir ve bu skoru etkileyen bölgeleri gösterir.",
    note: "Skor bir tahmindir, kanıt değildir. Önemli kararlarda görselin kaynağını da doğrulayın.",
    stage: "Görsel alanı", drop: "Görseli buraya bırakın", paste: "veya panodan yapıştırın (Ctrl+V)", pick: "Dosya seç",
    limits: "JPEG, PNG, WebP. En fazla 20 MB. Birden fazla dosya seçebilirsiniz.",
    pending: "İnceleniyor…", pending_note: "Görsel parçalara ayrılıp modelden geçiriliyor.",
    out_of: "/100 yapaylık skoru", score_label: (n) => `Yapaylık skoru 100 üzerinden ${n}`,
    real: "Gerçek", unsure: "Kararsız", ai: "Yapay", notphoto: "Ekran görüntüsü",
    v_real: "Gerçek görünüyor", v_unsure: "Kararsız", v_ai: "Yapay görünüyor", v_notphoto: "Fotoğraf değil",
    e_real: "Bu bir tahmindir, tek başına kanıt sayılmaz.", e_ai: "Bu bir tahmindir, tek başına kanıt sayılmaz.",
    e_unsure: "Model bu görselde iki yöne de yeterince güvenmiyor.",
    e_notphoto: "Bu dosya bir ekran görüntüsü, yazı veya belge gibi görünüyor. Model yalnızca fotoğraf ve resimler için eğitildi, bu yüzden skor göstermiyoruz. İçindeki fotoğrafı incelemek için yalnızca o bölümü kırpıp yükleyin.",
    heat: "Skoru etkileyen bölgeleri göster", toward_ai: "yapay yönünde", toward_real: "gerçek yönünde",
    traces: "Dosya izleri", details: "Ayrıntılar", size: "Boyut", format: "Biçim", time: "Süre", again: "Başka görsel seç",
    f_prompt: "Dosyada görsel üretim aracına ait istem veya ayar kaydı var.",
    f_c2pa_ai: "Köken bilgisi bu görseli yapay zekâ üretimi olarak işaretliyor (imza doğrulanmadı).",
    f_c2pa: "Dosyada C2PA köken bilgisi var (imza doğrulanmadı).",
    f_software: (v) => `Yazılım etiketi: ${v}`, f_camera: (v) => `Kamera bilgisi: ${v} (değiştirilebilir bir alandır).`,
    f_none: "Köken veya kamera bilgisi bulunamadı. Paylaşım siteleri bu bilgileri sildiği için tek başına bir anlam taşımaz.",
    failed: "Görsel incelenemedi", failed_short: "İncelenemedi",
    not_image: "Bu dosya bir görsel değil. JPEG, PNG veya WebP seçin.",
    too_large: "Dosya 20 MB sınırını aşıyor. Daha küçük bir kopya deneyin.",
    unreadable: "Dosya açılamadı. Bozuk veya desteklenmeyen bir görsel olabilir.",
    not_ready: "Model henüz hazır değil. Birkaç saniye sonra yeniden deneyin.",
    no_model: "Model yüklenemediği için inceleme yapılamıyor.",
    no_server: "Sunucuya ulaşılamadı. Uygulamanın çalıştığından emin olun.", unexpected: "Sunucu beklenmeyen bir yanıt verdi.",
    session: "Bu oturumda incelenenler", clear: "Listeyi temizle", pasted: "Yapıştırılan görsel",
    accuracy: "Ne kadar doğru?",
    accuracy_note: "Modelin eğitimde görmediği görsellerde ölçüldü. Kalan görseller ya kaçırıldı ya da “kararsız” sayıldı.",
    t_guncel: "Güncel üreticiler", t_whatsapp: "WhatsApp benzeri sıkıştırma", t_reddit: "Reddit görselleri",
    percent: (n) => `%${n}`, caught: "yapay görsel yakalandı",
    false_alarm: (p, n) => `Gerçek fotoğrafların %${p} kadarına yanlışlıkla “yapay” dedi. Toplam ${n.toLocaleString("tr")} görsel.`,
    privacy: "Görseller yalnızca bu bilgisayarda işlenir ve kaydedilmez.",
  },
  en: {
    title: "Sahimi: is this image real or AI?",
    home: "Home", language: "Language", theme: "Dark theme",
    loading: "Loading model…", offline: "Can't reach the server", load_failed: (e) => `Model failed to load: ${e}`,
    hero1: "Is it real?", hero2: "Upload, find out.",
    lead: "Sahimi gives an image an AI score from 0 to 100 and shows the areas that drove it.",
    note: "The score is an estimate, not proof. For important decisions, check where the image came from too.",
    stage: "Image area", drop: "Drop an image here", paste: "or paste from the clipboard (Ctrl+V)", pick: "Choose file",
    limits: "JPEG, PNG, WebP. Up to 20 MB. You can choose several files.",
    pending: "Checking…", pending_note: "The image is being split into parts and run through the model.",
    out_of: "/100 AI score", score_label: (n) => `AI score ${n} out of 100`,
    real: "Real", unsure: "Unsure", ai: "AI", notphoto: "Screenshot",
    v_real: "Looks real", v_unsure: "Unsure", v_ai: "Looks AI-made", v_notphoto: "Not a photo",
    e_real: "This is an estimate, not proof on its own.", e_ai: "This is an estimate, not proof on its own.",
    e_unsure: "The model isn't confident either way on this image.",
    e_notphoto: "This file looks like a screenshot, text or document. The model was trained only on photos and pictures, so we don't show a score. To check a photo inside it, crop to that part and upload it.",
    heat: "Show the areas that drove the score", toward_ai: "toward AI", toward_real: "toward real",
    traces: "File traces", details: "Details", size: "Size", format: "Format", time: "Time", again: "Choose another image",
    f_prompt: "The file contains a prompt or settings saved by an image generator.",
    f_c2pa_ai: "Its content credentials mark this image as AI-generated (signature not verified).",
    f_c2pa: "The file has C2PA content credentials (signature not verified).",
    f_software: (v) => `Software tag: ${v}`, f_camera: (v) => `Camera tag: ${v} (this field can be edited).`,
    f_none: "No origin or camera information found. Sharing sites strip it, so this means nothing on its own.",
    failed: "Couldn't check this image", failed_short: "Not checked",
    not_image: "This file isn't an image. Choose a JPEG, PNG or WebP.",
    too_large: "The file is over the 20 MB limit. Try a smaller copy.",
    unreadable: "Couldn't open the file. It may be damaged or in an unsupported format.",
    not_ready: "The model isn't ready yet. Try again in a few seconds.",
    no_model: "Images can't be checked because the model failed to load.",
    no_server: "Couldn't reach the server. Make sure the app is running.", unexpected: "The server sent an unexpected response.",
    session: "Checked in this session", clear: "Clear list", pasted: "Pasted image",
    accuracy: "How accurate is it?",
    accuracy_note: "Measured on images the model never saw in training. The rest were missed or marked “unsure”.",
    t_guncel: "Current generators", t_whatsapp: "WhatsApp-like compression", t_reddit: "Reddit images",
    percent: (n) => `${n}%`, caught: "of AI images caught",
    false_alarm: (p, n) => `Wrongly called about ${p}% of real photos AI. ${n.toLocaleString("en")} images in total.`,
    privacy: "Images are processed only on this computer and are not saved.",
  },
};

let lang = document.documentElement.lang === "en" ? "en" : "tr";

function t(key, ...args) {
  const text = TEXTS[lang][key];
  return typeof text === "function" ? text(...args) : text;
}

function translatePage() {
  document.documentElement.lang = lang;
  document.title = t("title");
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-label]")) el.setAttribute("aria-label", t(el.dataset.i18nLabel));
  markLang();
}

function markLang() {
  for (const el of document.querySelectorAll("[data-lang]")) el.setAttribute("aria-pressed", el.dataset.lang === lang);
}
