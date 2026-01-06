document.addEventListener("DOMContentLoaded", function(){
  const h = document.querySelector('.gov-header');
  if(!h) return;
  setInterval(()=>{
    h.style.boxShadow = '0 6px 30px rgba(0,74,173,0.08)';
    setTimeout(()=> h.style.boxShadow='0 3px 8px rgba(0,0,0,0.05)', 400)
  }, 3000);
});
