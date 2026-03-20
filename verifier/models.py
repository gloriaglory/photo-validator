from django.db import models

class PassportScan(models.Model):
    image = models.ImageField(upload_to='scans/')
    status = models.CharField(max_length=20)
    message = models.TextField()
    pitch = models.FloatField(null=True, blank=True)
    yaw = models.FloatField(null=True, blank=True)
    blur_score = models.FloatField(null=True, blank=True)
    brightness = models.FloatField(null=True, blank=True)
    age = models.IntegerField(null=True, blank=True)
    gender = models.CharField(max_length=20, null=True, blank=True)
    race = models.CharField(max_length=50, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Scan {self.id} - {self.status}"
