# Mistakes of `base_test_few` on the test split

Sentences with at least one mistake: 731 of 867

| Kind | Count | PER | ORG | LOC |
|---|---:|---:|---:|---:|
| missed | 580 | 173 | 202 | 205 |
| spurious | 560 | 255 | 85 | 220 |
| not_copied | 343 | 184 | 61 | 98 |
| boundary | 138 | 84 | 22 | 32 |
| invalid | 84 | 0 | 0 | 0 |
| type | 61 | 6 | 37 | 18 |
| both | 46 | 5 | 26 | 15 |

## 40 sentences sampled with seed 0, for reading

**Row 491.** कॉलेज की बीएससी तृतीय वर्ष की छात्रा रितिका , बीएससी द्वितीय वर्ष की छात्राओं मानसी , मधु , काजल गिल , मीनू और बीए द्वितीय वर्ष की टीनू दहिया , पूजा , प्रियंका , नेहा दहिया , बीएससी द्वितीय वर्ष ( मैथ ऑर्नस ) की प्रिया ने कांस्य पदक हासिल किया ।

* not_copied: gold - | predicted रिस्ति (PER)
* not_copied: gold - | predicted का काजल गिल (PER)
* spurious: gold - | predicted कांस्य पदक (PER)
* missed: gold काजल गिल (PER) | predicted -
* missed: gold पूजा (PER) | predicted -
* missed: gold प्रियंका (PER) | predicted -
* missed: gold नेहा दहिया (PER) | predicted -

**Row 532.** वह अपने पांच साथियों के साथ शफीपुर गांव में भैंस खरीदने ग्रेटर नोएडा से परी चौक के रास्ते एक्सप्रेसवे होते हुए सूमो से शफीपुर जा रहा था ।

* not_copied: gold - | predicted सुझा स्वराज (PER)
* not_copied: gold - | predicted सुमो (LOC)
* spurious: gold - | predicted सूमो (LOC)
* missed: gold शफीपुर (LOC) | predicted -
* missed: gold शफीपुर (LOC) | predicted -

**Row 45.** वह बॉक्स में और संगठन के बाहर भी तकनीक में महिलाओं को बढ़ावा देने का प्रयास करती है ।

* not_copied: gold - | predicted सुझा (PER)
* missed: gold बॉक्स (ORG) | predicted -

**Row 334.** आज देश में बैंकों के बीच उपलब्ध सबसे व्यापक डिजिटल प्लेटफॉर्म है ।

* not_copied: gold - | predicted बैंक (ORG)

**Row 635.** उधर , जिला को स्वीकृत 107 केंद्रों में से 80 को खोलने बारे में प्रदेश के सामाजिक न्याय एवं अधिकारिता विभाग ने अधिसूचना जारी कर दी है , जबकि अन्य बचे 27 केंद्रों के संबंध में औपचारिकताएं पूरी करने को कहा गया है ।

* spurious: gold - | predicted उधर (LOC)
* spurious: gold - | predicted जिला (LOC)
* not_copied: gold - | predicted 107 केंद्र (PER)
* not_copied: gold - | predicted 80 केंद्र (PER)
* boundary: gold सामाजिक न्याय एवं अधिकारिता विभाग (ORG) | predicted प्रदेश के सामाजिक न्याय एवं अधिकारिता विभाग (ORG)

**Row 605.** बाबरिया का बयान इस मायने में अहम है कि कुछ दिन पहले ही बसपा के प्रदेश अध्यक्ष नर्मदा प्रसाद अहिरवार ने कांग्रेस के साथ गठबंधन की अटकलों को खारिज कर दिया था .

* type: gold बाबरिया (PER) | predicted बाबरिया (LOC)
* not_copied: gold - | predicted نسमния (LOC)
* not_copied: gold - | predicted N नर्मदा प्रसाद अहिरवार (PER)
* missed: gold नर्मदा प्रसाद अहिरवार (PER) | predicted -
* missed: gold कांग्रेस (ORG) | predicted -

**Row 515.** टेंडर करवाने के बाद इनको खाद्य आपूर्ति निगम द्वारा सरकार के पास फाइनल मंजूरी के लिए भेज गया था , लेकिन वहां इनको फाइनल करने में वक्त लग गया ।

* spurious: gold - | predicted टेंडर (PER)
* missed: gold खाद्य आपूर्ति निगम (ORG) | predicted -

**Row 387.** जो २००८ में हुई थी .

* spurious: gold - | predicted २००८ (LOC)

**Row 594.** कांग्रेस ने नरेंद्र मोदी सरकार पर कारोबार करने का माहौल बिगाड़ने का आरोप लगाते हुए सोमवार को कहा कि . . .

* invalid: gold - | predicted -
* raw output: `{"entities": [{"text": "कांग्रेस", "type": "PER"}, {"text": " नरेंद्र मोदी सरकार", "type": "PER"}, {"text": "सोमवार", "type": "DATE"}]}`

**Row 459.** हर कोई जानता है कि नाथूराम गोडसे ने ही गांधीजी की हत्या की , जिसके बाद उसे पकड़ा गया और मुकदमा चलाने के बाद मौत की सजा सुनाई गई ।

* not_copied: gold - | predicted नथूराम गोडसे (PER)
* not_copied: gold - | predicted मृतक (PER)
* not_copied: gold - | predicted मत (LOC)
* missed: gold नाथूराम गोडसे (PER) | predicted -

**Row 711.** इंडिया रैंकिंग 2017 : देश का टॉप इंजीनियरिंग कॉलेज बना IIT मद्रास

* invalid: gold - | predicted -
* raw output: `{"entities": [{"text": "इंडिया", "type": "LOC"}, {"text": "रैंकिंग", "type": "ORG"}, {"text": "2017", "type": "DATE"}, {"text": "देश का टॉप", "type": "PER"}], "count": 1}`

**Row 277.** डुप्री संयुक्त राज्य अमेरिका के दक्षिण डकोटा राज्य की ज़ीबैक काउण्टी की काउण्टी सीट है ।

* both: gold ज़ीबैक (LOC) | predicted ज़ीबैक काउण्टी की काउण्टी (PER)
* missed: gold डुप्री (LOC) | predicted -

**Row 625.** उसी आधार पर विभाग ने झरिया के ठेकेदार लाल बहादुर सिंह के घर - दफ्तर पर छापेमारी की कार्रवाई की और बैंक ऑफ इंडिया की एक ही शाखा में लाल बहादुर सिंह और उनके रिश्तेदारों के नाम पर खोले गये 15 बैंक खातों से 100 करोड़ रुपये के आसपास नगदी बरामद किया .

* missed: gold लाल बहादुर सिंह (PER) | predicted -
* missed: gold बैंक ऑफ इंडिया (ORG) | predicted -

**Row 172.** प्रेषित पौलुस ने भजन 40:8 में दिए शब्दों को मसीहा या ख्रिस्त पर लागू करते हुए लिखाः " जब मसीह [ यीशु ] दुनिया में आया तो उसने कहाः

* boundary: gold पौलुस (PER) | predicted प्रेषित पौलुस (PER)
* spurious: gold - | predicted मसीहा (PER)
* spurious: gold - | predicted दुनिया में आया (LOC)
* missed: gold ख्रिस्त (PER) | predicted -

**Row 363.** इस्लामाबाद के सोशल मीडिया अधिकार समूह

* not_copied: gold - | predicted इस्लाबाद (LOC)
* missed: gold इस्लामाबाद (LOC) | predicted -

**Row 173.** बलिदान और चढ़ावा तू ने नहीं चाहा , मगर तू ने मेरे लिए एक शरीर तैयार किया ।

* spurious: gold - | predicted बलिदान (PER)
* not_copied: gold - | predicted चेटावा (PER)
* spurious: gold - | predicted तू (PER)
* spurious: gold - | predicted मेरे लिए (PER)

**Row 114.** परिषद ने वर्ष 2000 - 2001 के दौरान 1,382 मामलों का निपटारा किया ।

* spurious: gold - | predicted परिषद (ORG)

**Row 753.** राजस्थान स्कूल शिक्षा परिषद् के आयुक्त प्रदीप कुमार बोरड़ ने बताया कि विद्यालय बालसभाओं का आयोजन प्रातः 8 से 11 बजे के दौरान किया जाएगा ।

* boundary: gold स्कूल शिक्षा परिषद् (ORG) | predicted राजस्थान स्कूल शिक्षा परिषद् (ORG)

**Row 321.** तेलंगानाः असदुद्दीन ओवैसी और चार अन्य को 2005 मुतंगी मस्जिद विध्वंस मामले में कोर्ट ने किया बरी ।

* not_copied: gold - | predicted असंदुद्दीन ओवैसी (PER)
* spurious: gold - | predicted चार अन्य (PER)
* missed: gold तेलंगानाः (LOC) | predicted -
* missed: gold असदुद्दीन ओवैसी (PER) | predicted -
* missed: gold मुतंगी मस्जिद (ORG) | predicted -

**Row 658.** बठिंडा में शनिवार को केंद्रीय मंत्री अर्जुन राम मेघवाल सीएए व एनआरसी पर जागरूकता अभियान के दौरान पत्रकारों से बातचीत करते हुए ।

* invalid: gold - | predicted -
* raw output: `{"entities": [{"text": "बठिंडा", "type": "LOC"}, {"text": "शनिवार", "type": "DATE"}, {"text": "अर्जुन राम मेघवाल", "type": "PER"}, {"text": "सीएए", "type": "ORG"}, {"text": "एनआरसी", "type": "ORG"}]}`

**Row 857.** 10 लाख रुपए के इनाम पर कोई टिप्पणी नहीं की , लेकिन ट्रेनिंग बेस के करीब घर चाहती हैं स्वप्ना - Firstpost Hindi

* not_copied: gold - | predicted सुव्यवस्थित (LOC)
* missed: gold Firstpost Hindi (ORG) | predicted -

**Row 733.** कुल्लू — कुल्लू भ्रष्टाचार मामले को लेकर विजिलेंस की एसआईयू टीम गुरुवार को प्रदेश उच्च न्यायालय में अपनी रिपोर्ट पेश करेगी ।

* spurious: gold - | predicted कुल्लू (LOC)
* missed: gold विजिलेंस (ORG) | predicted -
* missed: gold एसआईयू (ORG) | predicted -
* missed: gold प्रदेश उच्च न्यायालय (ORG) | predicted -

**Row 182.** क्रिप्टन के मुख्य गिर रहा है .

* spurious: gold - | predicted क्रिप्टन (ORG)

**Row 398.** जांच के लिए थ्रोट स्वाब , पेशाब , रक्त आदि के नमूने लिए जाते हैं .

* spurious: gold - | predicted थ्रोट स्वाब (PER)
* spurious: gold - | predicted पेशाब (LOC)
* spurious: gold - | predicted रक्त (LOC)
* spurious: gold - | predicted नमूने (PER)

**Row 118.** संविधान पीठ के अन्य सदस्यों में न्यायमूर्ति एसए बोबडे , न्यायमूर्ति धनन्जय वाई चन्द्रचूड , न्यायमूर्ति अशोक भूषण और न्यायमूर्ति एस अब्दुल नजीर भी शामिल रहे .

* not_copied: gold - | predicted न्यायिक एसए बोबडे (PER)
* not_copied: gold - | predicted न्यायिक धनन्जय वाई चन्द्रचूड (PER)
* not_copied: gold - | predicted न्यायिक अशोक भूषण (PER)
* not_copied: gold - | predicted न्यायिक एस अब्दुल नजीर (PER)
* missed: gold एसए बोबडे (PER) | predicted -
* missed: gold धनन्जय वाई चन्द्रचूड (PER) | predicted -
* missed: gold अशोक भूषण (PER) | predicted -
* missed: gold एस अब्दुल नजीर (PER) | predicted -

**Row 85.** उपराष्ट्रपति एम वेंकैया नायडू और पंजाब के मुख्यमंत्री अमरिंदर सिंह ने पिछले साल 26 नवंबर को गुरदासपुर जिले में करतारपुर गलियारे की आधारशिला रखी थी ।

* not_copied: gold - | predicted गुरदासपुर जिला (LOC)
* boundary: gold करतारपुर (LOC) | predicted करतारपुर गलियारे (LOC)
* missed: gold पंजाब (LOC) | predicted -
* missed: gold गुरदासपुर (LOC) | predicted -

**Row 831.** उन्हें कयान गादिया काफी पसंद आया ।

* not_copied: gold - | predicted कायन गादिया (PER)
* missed: gold कयान गादिया (PER) | predicted -

**Row 427.** समूचे भारत के लिए इलेक्ट्रॉनिक ट्रेड पोर्टल नेशनल एग्रीकल्चर मार्केट ( एनएएम ) केन्द्र सरकार द्वारा इस दिशा में उठाया गया एक महत्वपूर्ण कदम है ।

* boundary: gold भारत (LOC) | predicted समूचे भारत (LOC)
* not_copied: gold - | predicted राष्ट्रीय एग्रीकल्चर मार्केट ( एनएएम ) केन्द्र सरकार (ORG)
* missed: gold एनएएम (ORG) | predicted -
* missed: gold केन्द्र सरकार (ORG) | predicted -

**Row 588.** तमिलनाडु का शिवगंगा लोकसभा क्षेत्र वित्त मंत्री पी चिदंबरम का गढ़ माना जाता है , लेकिन इस बार वे चुनावी मैदान से बाहर हैं और उनकी पूरी कोशिश है कि उनके बेटे कार्ती पहली बार लोकसभा में निर्वाचित हों हालांकि यह इतना आसान नहीं लगता है ।

* boundary: gold शिवगंगा (LOC) | predicted शिवगंगा लोकसभा क्षेत्र (LOC)
* spurious: gold - | predicted गढ़ माना जाता है (PER)
* missed: gold कार्ती (PER) | predicted -

**Row 686.** उनको सम्मानित करने के साथ युवाओं को सेना व पुलिस में भर्ती होकर देश सेवा के लिए जागरुक किया जाएगा ।

* invalid: gold - | predicted -
* raw output: `{"entities": [{"text": "सु स्वराज", "type": "PER"}, {"text": "सेना", "type": "ORG"}, {"text": "पुलिस", "type": "ORG"}, {"text": "देश सेवा", "type": "VERB"}]}`

**Row 120.** आत्म - निर्भर भारत ऐप इनोवेशन चैलेंज ट्रैक 1 को निम्नलिखित 8 व्यापक श्रेणियों में लॉन्च किया जा रहा हैः - कार्यालय उत्पादकता और घर से काम सामाजिक नेटवर्किंग ई - लर्निंग मनोरंजन स्वास्थ्य और तंदुरूस्ती एग्रीटेक और फिन - टेक सहित व्यवसाय समाचार खेल इस प्रत्येक श्रेणी के भीतर कई उप श्रेणियां हो सकती हैं ।

* spurious: gold - | predicted आत्म (PER)
* spurious: gold - | predicted भारत (LOC)
* spurious: gold - | predicted ऐप (ORG)
* not_copied: gold - | predicted Innovation Challenge Track 1 (ORG)
* not_copied: gold - | predicted 8 व्यापक श्रेणियां (ORG)

**Row 455.** उल्लेखनीय है कि प्रणब मुखर्जी लंबे समय तक कांग्रेस के दिग्गज नेता रह चुके हैं ।

* missed: gold कांग्रेस (ORG) | predicted -

**Row 546.** इसके बाद पथ संचलन कार्यक्रम वहां से शुरु होकर बस स्टैंड , कॉलेज चौक , हॉस्पिटल चौक , कर्पूरी चौक होते हुए संपूर्ण नगर भ्रमण करते हुए रासबिहारी हाई स्कूल के मैदान के सामने संपूर्ण पथ संचलन में शामिल सभी स्वयंसेवक पहुंचे .

* not_copied: gold - | predicted सुझा (PER)
* boundary: gold रासबिहारी हाई स्कूल (LOC) | predicted रासबिहारी (LOC)
* spurious: gold - | predicted हाई स्कूल (PER)
* missed: gold कॉलेज चौक (LOC) | predicted -
* missed: gold हॉस्पिटल चौक (LOC) | predicted -
* missed: gold कर्पूरी चौक (LOC) | predicted -

**Row 405.** इसमें विटामिन ए , बी , सी और ई की भरपूर मात्रा होती है ।

* spurious: gold - | predicted विटामिन ए (PER)

**Row 743.** उधर , एसडीओ कर्मबीर सिंह ने बताया की इसका प्रस्ताव पास करके भेजा हुआ है ।

* boundary: gold एसडीओ कर्मबीर सिंह (PER) | predicted एसडीओ (PER)
* not_copied: gold - | predicted दारू (PER)
* spurious: gold - | predicted कर्मबीर सिंह (PER)
* not_copied: gold - | predicted तहर (LOC)

**Row 777.** छतरपुर के आया नगर में पांच एमजीडी क्षमता का पंप हाउस बनेगा ।

* missed: gold आया नगर (LOC) | predicted -
* missed: gold एमजीडी (ORG) | predicted -

**Row 260.** इससे पहले महाराष्ट्र में उद्धव ठाकरे के नेतृत्व में शिवसेना ने कांग्रेस और नेशनलिस्ट कांग्रेस पार्टी ( एनसीपी ) के साथ मिलकर सूबे में सरकार बनाई है .

* not_copied: gold - | predicted नेशनलिस्ट कांग्रेस पार्टी ( एनसीपी) (ORG)
* spurious: gold - | predicted सूबे (LOC)
* missed: gold महाराष्ट्र (LOC) | predicted -
* missed: gold नेशनलिस्ट कांग्रेस पार्टी (ORG) | predicted -
* missed: gold एनसीपी (ORG) | predicted -

**Row 678.** हालांकि इस जमीन पर साल 1947 से आदिवासियों का कब्जा बरकरार है , लेकिन पटना से आईएएस का एक धीरज नाम का आदमी हर साल आकर आदिवासियों से प्रति बीघे लगान वसूलने आता था .

* not_copied: gold - | predicted अदिवासी (PER)
* type: gold आईएएस (ORG) | predicted आईएएस (PER)
* spurious: gold - | predicted धीरज (PER)

**Row 557.** इन दोनों के अलावा कंगारू टीम की ओर से ग्लेन मैक्सवेल ने भी 31 गेंदो पर 47 रनों की तेज पारी खेली .

* spurious: gold - | predicted कंगारू टीम (ORG)
* missed: gold ग्लेन मैक्सवेल (PER) | predicted -

**Row 646.** राष्ट्रीय उत्थान रामलीला क्लब के रामलीला कलाकारों की आरती के साथ आतिशबाजी संग मनाए गए दशहरा उत्सव में अच्छी खासी भीड़ नर नारी बच्चे और बच्चियां रंग बिरंगे परिधानों में शोभायमान हो रहे थे ।

* not_copied: gold - | predicted रामलीला कलाकार (PER)
* not_copied: gold - | predicted दशानी (LOC)
* not_copied: gold - | predicted दशानी उत्सव (LOC)
* spurious: gold - | predicted नर नारी बच्चे और बच्चियां (PER)
* not_copied: gold - | predicted रंग बिरंगे परिधान (LOC)
* spurious: gold - | predicted बच्चे और बच्चियां (PER)
