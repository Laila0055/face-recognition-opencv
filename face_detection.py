"""
Face Recognition (Detection) Project using OpenCV
مشروع التعرف على الوجوه باستخدام مكتبة OpenCV
---------------------------------------------------
This script opens the webcam, detects human faces in real-time
using a pre-trained Haar Cascade classifier, and draws a rectangle
around each detected face along with a live face counter.

الفكرة: نفتح الكاميرا، ونستخدم نموذج Haar Cascade الجاهز في OpenCV
للتعرف على الوجوه في كل إطار (frame)، ثم نرسم مربع حول كل وجه مكتشف.
"""

import cv2

def main():
    # 1) تحميل نموذج Haar Cascade الجاهز للتعرف على الوجوه
    #    Load the pre-trained Haar Cascade face detector shipped with OpenCV
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(face_cascade_path)

    if face_cascade.empty():
        raise IOError("تعذر تحميل ملف Haar Cascade. تأكد من تثبيت مكتبة OpenCV بشكل صحيح.")

    # 2) فتح الكاميرا (الرقم 0 يعني الكاميرا الافتراضية بالجهاز)
    #    Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise IOError("تعذر فتح الكاميرا. تأكد أن الكاميرا متصلة وغير مستخدمة ببرنامج آخر.")

    print("اضغط على مفتاح 'q' لإغلاق البرنامج...")

    while True:
        # 3) قراءة إطار (frame) واحد من الكاميرا
        ret, frame = cap.read()
        if not ret:
            print("تعذرت قراءة إطار من الكاميرا.")
            break

        # 4) تحويل الصورة إلى تدرج رمادي (يسرّع عملية الكشف)
        #    Convert frame to grayscale for faster detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 5) اكتشاف الوجوه داخل الإطار
        #    Detect faces in the current frame
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,   # مدى تصغير الصورة تدريجيًا للبحث عن وجوه بأحجام مختلفة
            minNeighbors=5,    # عدد الجيران المطلوب لاعتبار المنطقة وجهًا فعليًا (تقليل الإيجابيات الخاطئة)
            minSize=(30, 30)   # أصغر حجم وجه يمكن اكتشافه
        )

        # 6) رسم مربع حول كل وجه مكتشف + كتابة تسمية
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 7) عرض عدد الوجوه المكتشفة أعلى الشاشة
        cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        # 8) عرض الإطار الناتج في نافذة
        cv2.imshow("Face Detection - OpenCV Project", frame)

        # 9) الخروج من البرنامج عند الضغط على 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 10) تحرير الكاميرا وإغلاق كل النوافذ
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()