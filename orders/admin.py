from django.contrib import admin

from .models import KnowledgeDocument, Order, Product, RefundRequest

admin.site.register(Product)
admin.site.register(Order)
admin.site.register(RefundRequest)
admin.site.register(KnowledgeDocument)
