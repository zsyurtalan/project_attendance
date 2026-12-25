# Etik rehberler: yüz biyometrisi ve kamuya açık veri

## Kamuya açık yüz görüntülerini tanıma araştırmasında kullanmak etik açıdan yeterince meşru kılar mı?

### Takeaway
Kamuya açık erişim, yüz tanıma araştırması için otomatik olarak etik onay veya veri sahiplerinin bu özel amaç için rızası anlamına gelmez. IEEE Biometrics Council, araştırma veri tabanlarının araştırma amacıyla erişilebilir olmasının yanında uygun izin ve/veya rıza altında toplanmış olmasını bir ölçüt olarak veriyor; UNESCO da kişisel verinin yaşam döngüsü boyunca korunmasını, meşru amaç ve geçerli dayanak/rıza düşünülmesini öneriyor.

### Cited Findings
- IEEE Biometrics Council’ın biyometrik veri tabanı listesi, kaynakların yalnızca araştırma amaçlı kamuya açık olmasını değil, uygun onay ve/veya rıza ile toplanmış olmasını ve asgari kaliteyi de aradığını belirtiyor. Bu, listeleme/erişim durumunun tek başına etik uygunluk kararı olmadığını destekler. — [IEEE Biometrics Council: Biometric Databases](https://ieee-biometrics.org/resources/biometric-databases/)
- UNESCO’nun AI Etiği Tavsiyesi mahremiyetin AI sistemlerinin yaşam döngüsü boyunca korunmasını; kişisel verinin toplanması, kullanılması, paylaşılması, arşivlenmesi ve silinmesinin hukuki ve etik çerçevelerle uyumlu olmasını; meşru amaç ve geçerli işleme dayanağı/rıza gibi güvenceleri vurgular. Tavsiye, biyometrik veriyi hassas kişisel veri örnekleri arasında sayar. — [UNESCO Recommendation on the Ethics of AI](https://www.unesco.org/en/legal-affairs/recommendation-ethics-artificial-intelligence)
- EDPB rehberi, biyometrik şablonların bir görüntüden özellik çıkarımıyla elde edilebildiğini ve yüz tanıma amacıyla belirli bir kişiyi benzersiz biçimde tanımlamak için işlendiğinde biyometrik verinin özel hassasiyet taşıdığını açıklar. Hukuki ayrıntıları GDPR’ye özgüdür; burada genel etik değerlendirme için yalnızca biyometrinin mahremiyet riskini göstermektedir. — [EDPB Guidelines 3/2019](https://www.edpb.europa.eu/system/files/documents/files/file1/edpb_guidelines_201903_video_devices_en_0.pdf#page=19)
- Pennsylvania Üniversitesi IRB rehberi, kamuya açık sosyal medya verisinin bazı koşullarda IRB anlamında insan deneği araştırması sayılmayabileceğini, fakat kamuya açık olması etik değerlendirme ihtiyacını ortadan kaldırmadığını; fotoğraf ve videolarda özellikle dikkat edilmesini söyler. Bu, kurumlara göre IRB kararı ile etik sorumluluğun ayrı konular olabileceğini gösterir. — [Penn IRB: Use of Social Media as a Research Activity](https://irb.upenn.edu/homepage/social-behavioral-homepage/guidance/types-of-social-behavioral-research/use-of-social-media-as-a-research-activity/)

### Inferences
- Yüz fotoğrafını kimlik eşleştirmesi için embedding/şablona dönüştürmek, sıradan görüntü işleme analizinden daha yüksek mahremiyet riski doğurur. “İnternetten indirilebiliyor” veya “public subset” olması, veri sağlayıcının lisans/amaç koşullarını ve katılımcıların bilgilendirilmiş rıza kapsamını çözmez.
- Araştırmacılar veri sağlayıcının kullanım şartlarını saklamalı, kapsamı (yalnızca deney mi, makale/tezde yayın mı, türetilmiş embedding paylaşımı mı) açıkça kontrol etmeli; kurumlarının etik kurulundan/araştırma uyum biriminden bu ikincil kullanımın onay, muafiyet veya karar yazısı gerektirip gerektirmediğini öğrenmelidir.

### Gaps
- Bu genel ilkeler belirli ICFD sürümünün, public klasörünün veya araştırmacının ülke/kurum kurallarının şartlarını belirlemez. Belirli veri alt kümesinin açık lisansı, kayıtlı kullanım şartı ve etik kurul değerlendirmesi ayrıca doğrulanmalıdır.
- İmzalı lisans sözleşmesinin henüz karşı tarafça onaylanmamış olması konusunda etik kaynaklar tek başına sözleşme oluşup oluşmadığını belirleyemez; veri sağlayıcı/kurum hukuk biriminden yazılı yanıt gerekir.

## Yüz görüntülerini, tanınabilir çıktıları veya türetilmiş biyometrik verileri yayınlamak için hangi önlemler gerekir?

### Takeaway
Makale ve ek materyallerde yüz görsellerinin veya kimliği geri açığa çıkarabilecek biyometrik türevlerin yayımlanması ayrı bir risk değerlendirmesi gerektirir. Etik yayın yaklaşımı, izin ve veri sahibinin mahremiyetini gözetmeyi; gereksiz görüntü/kimlik/embedding paylaşımını sınırlamayı ve güvenliği sağlamayı gerektirir.

### Cited Findings
- UNESCO, kişisel verilerin bütün yaşam döngüsünde korunmasını, erişim/silme hakları ve hassas veri güvencelerini, ayrıca AI/algoritmik sistemler için mahremiyet ve etik etki değerlendirmesini önerir. — [UNESCO Recommendation on the Ethics of AI](https://www.unesco.org/en/legal-affairs/recommendation-ethics-artificial-intelligence)
- EDPB, biyometrik veri işleme için amaca özgülük, bilgilendirme, güvenlik ve veri koruma etki değerlendirmesi gibi tedbirleri ele alır; rehberin kapsamı GDPR ve video cihazlarıdır. — [EDPB Guidelines 3/2019](https://www.edpb.europa.eu/documents/guideline/guidelines-32019-on-processing-of-personal-data-through-video-devices_ga)
- ICMJE yayın etiği önerileri, tanınabilir hasta/katılımcı görüntülerinin yayımlanmasında kişinin bilgilendirilmiş onamını arar; gözleri bantlamak anonimlik sağlamaz. Bu rehber tıbbi dergiler bağlamındadır, ancak görüntünün tanınabilirliğini ciddiye alma ilkesini açıkça gösterir. — [ICMJE: Protection of Research Participants](https://www.icmje.org/recommendations/browse/roles-and-responsibilities/protection-of-research-participants.html)
- NIST, yüz tanıma hata oranlarının görüntü kalitesi ve demografik özelliklere göre değişebildiğini rapor eder; kötü ışık ve kamera açısı yanlış negatifleri etkileyebilir. Bu nedenle küçük ve homojen örneklemlerden genel performans veya adalet iddiaları çıkarılamaz. — [NIST: Demographic Effects in Face Recognition](https://pages.nist.gov/frvt/html/frvt_demographics.html)

### Inferences
- Makalede örnek yüzler zorunlu değilse göstermemek; gerekiyorsa açıkça izinli, sentetik veya yeterince anonimleştirilmiş örnek kullanmak; gerçek kişilerin adlarını, öğrenci numaralarını ve tanımlayıcı anotasyonları yayımlamamak; embedding/ham görüntüleri ek materyal veya depoya koymamak daha güvenli varsayılanlardır.
- Yüz görüntüsünde göz bandı gibi kısmi maskeleme, yeniden tanımlamayı garanti biçimde önlemez. Rapor için mümkünse toplulaştırılmış istatistik, sentetik/kompozit örnek ve kod paylaşımı tercih edilmeli; türetilmiş özelliklerin de kimlik sızdırabileceği düşünülmelidir.
- Yalnızca on kişiden alınan örnekler, geniş nüfusa genellenebilir doğruluk veya demografik eşitlik sonucunu desteklemez; sonuçlar bu veri ve katılımcılarla sınırlı, keşif/uygulanabilirlik değerlendirmesi olarak sunulmalıdır.

### Gaps
- Hangi yüz görseli ve türetilmiş verinin gerçekten anonim sayılacağı kullanılan temsil, ek bilgiler ve erişim bağlamına bağlıdır; bu kaynaklar belirli embedding dosyası için anonimlik garantisi vermez.
- Hedef derginin insan katılımcı onamı ve veri paylaşım politikası değişebilir; makale gönderiminden önce o derginin güncel politikası kontrol edilmelidir.

